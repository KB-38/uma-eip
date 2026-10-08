#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XtbCalculator.py — xTB (GFN2) 后端 for iEIP-MLP

与 MlpCalculator.Gaussian09 完全同接口的即插即用替代:
    from XtbCalculator import XtbCalculator
    calc = XtbCalculator(charge=0, spin=2)     # spin 是多重度, 2 = 双线态

实现要点:
  - 每步能量+梯度通过子进程调用 xtb 二进制 (无 Python 绑定)
  - xtb --grad 直接写 ORCA 格式 .engrad (能量 Eh + 梯度 Eh/bohr), 单位已实测对拍:
        E[eV]   = E[Eh] * 27.211386245988
        F[eV/Å] = -grad[Eh/bohr] * 27.211386245988 / 0.529177249
    (grad 文件是 ∂E/∂x, 符号用 H2O 有限差分验证过)
  - ASE 层 (XtbASECalculator) 让 numerical_hessian / Sella 可直接复用
  - 每个计算器实例用一个持久 scratch 目录并保留 xtbrestart → 后续 SCF 热启动
    (122 原子实测: 冷启动 ~1.0 s, 热启动 ~0.5 s, 单线程)

环境变量:
  XTB_BIN          xtb 可执行文件路径 (默认: 先查 PATH, 再取常见安装路径)
  XTB_THREADS      xtb 线程数 (默认 1; 集群负载高时保持 1)
  XTB_KEEP_SCRATCH =1 保留 scratch 目录便于排错 (默认退出时删除)
"""

import atexit
import os
import shutil
import subprocess
import tempfile

import numpy as np

from ase.calculators.calculator import Calculator, all_changes

from MlpCalculator import Gaussian09

EV_PER_EH = 27.211386245988
BOHR2ANGS = 0.529177249
# Eh/bohr → eV/Å
GRAD_EHBOHR2EVEANGS = EV_PER_EH / BOHR2ANGS


def resolve_xtb_bin():
    """定位 xtb 可执行文件: XTB_BIN 环境变量 > PATH > 常见安装路径。"""
    cands = [os.environ.get('XTB_BIN'), shutil.which('xtb'),
             '/home/wkb/miniconda3/bin/xtb', '/usr/local/bin/xtb']
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return os.environ.get('XTB_BIN') or 'xtb'


def read_xtb_engrad(path):
    """读 xtb --grad 写出的 ORCA 格式 .engrad。

    返回 (energy_Eh, gradient_Eh_per_bohr[3N])。
    """
    lines = [l.strip() for l in open(path)
             if l.strip() and not l.strip().startswith('#')]
    natoms = int(lines[0])
    energy = float(lines[1])
    grad = np.array([float(x) for x in lines[2:2 + 3 * natoms]], dtype=np.float64)
    if grad.size != 3 * natoms:
        raise ValueError('engrad 梯度数不对: %d != %d' % (grad.size, 3 * natoms))
    return energy, grad


# -------------------------------------------------------------------
# ASE 层: 子进程调 xtb 的 ASE Calculator
# -------------------------------------------------------------------
class XtbASECalculator(Calculator):
    """ASE Calculator 封装 xtb 单点梯度 (GFN2)。

    owner 给定时, 每步的 charge / uhf 从 owner.charge / owner.multiplicity
    实时读取 (iEIP 会在 init_input 或 CLI 里改这两个值)。
    """

    implemented_properties = ['energy', 'forces']

    def __init__(self, owner=None, xtb_bin=None, gfn=2, charge=0, uhf=1,
                 n_threads=None, extra_args=None, timeout=3600,
                 reuse_restart=True):
        super().__init__()
        self.owner = owner
        self.xtb_bin = xtb_bin or resolve_xtb_bin()
        self.gfn = int(gfn)
        self.charge = int(charge)
        self.uhf = int(uhf)
        self.n_threads = int(n_threads if n_threads is not None
                             else os.environ.get('XTB_THREADS', '1'))
        self.extra_args = list(extra_args or [])
        self.timeout = float(timeout)
        self.reuse_restart = bool(reuse_restart)
        self._workdir = None
        self.ncalls = 0

    # -- scratch 目录 --
    def _get_workdir(self):
        if self._workdir is None or not os.path.isdir(self._workdir):
            self._workdir = tempfile.mkdtemp(prefix='xtbcalc_')
            if os.environ.get('XTB_KEEP_SCRATCH') != '1':
                atexit.register(self.cleanup)
        return self._workdir

    def cleanup(self):
        if self._workdir and os.path.isdir(self._workdir):
            shutil.rmtree(self._workdir, ignore_errors=True)
        self._workdir = None

    # -- 当前 charge/uhf --
    def _charge_uhf(self):
        if self.owner is not None:
            q = int(getattr(self.owner, 'charge', self.charge) or 0)
            mult = int(getattr(self.owner, 'multiplicity', self.uhf + 1) or 1)
            return q, max(mult - 1, 0)
        return self.charge, self.uhf

    def _write_xyz(self, path, symbols, positions):
        with open(path, 'w') as f:
            f.write('%d\n\n' % len(symbols))
            for s, p in zip(symbols, positions):
                f.write('%-2s %16.10f %16.10f %16.10f\n' % (s, p[0], p[1], p[2]))

    def calculate(self, atoms=None, properties=('energy', 'forces'),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)

        q, uhf = self._charge_uhf()
        d = self._get_workdir()
        xyz = os.path.join(d, 'coord.xyz')
        self._write_xyz(xyz, atoms.get_chemical_symbols(), atoms.get_positions())

        if not self.reuse_restart:
            restart = os.path.join(d, 'xtbrestart')
            if os.path.exists(restart):
                os.remove(restart)

        env = dict(os.environ,
                   OMP_NUM_THREADS=str(self.n_threads),
                   MKL_NUM_THREADS=str(self.n_threads),
                   OPENBLAS_NUM_THREADS=str(self.n_threads))
        cmd = [self.xtb_bin, 'coord.xyz', '--gfn', str(self.gfn),
               '-c', str(q), '-u', str(uhf), '--grad'] + self.extra_args

        engrad = os.path.join(d, 'coord.engrad')
        ok = False
        last = None
        for attempt in range(2):
            # 第 2 次尝试: 加迭代上限兜底 SCF 不收敛
            run_cmd = cmd if attempt == 0 else cmd + ['--iterations', '500']
            last = subprocess.run(run_cmd, cwd=d, capture_output=True,
                                  text=True, env=env, timeout=self.timeout)
            if os.path.exists(engrad):
                ok = True
                break
        if not ok:
            raise RuntimeError(
                'xtb 失败 (exit %d)\n--- stdout 尾部 ---\n%s\n--- stderr 尾部 ---\n%s'
                % (last.returncode, last.stdout[-2000:], last.stderr[-2000:]))

        energy_eh, grad_hb = read_xtb_engrad(engrad)
        self.results['energy'] = energy_eh * EV_PER_EH
        self.results['forces'] = -grad_hb.reshape(-1, 3) * GRAD_EHBOHR2EVEANGS
        self.ncalls += 1

    # -- Hessian: 用 xtb 自带 --hess (单次子进程, 内部 6N+1 次位移) --
    def run_hessian(self, symbols, positions, timeout=None):
        """跑 xtb --hess, 返回真单位 Hessian (Eh/bohr²), shape (3N, 3N)。

        注意: 直接用 --grad 做有限差分会让平动/转动零模带 ~1e-2 Eh/bohr²
        的污染(xtb 解析梯度在地理相邻点上不完全光滑), 超过 iEIP 判虚频的
        阈值(折算 ~1e-4 Eh/bohr²); xtb 自带 --hess 的零模是干净的(实测
        水与 122 原子体系均可), 所以 Hessian 一律走这条路。
        """
        q, uhf = self._charge_uhf()
        d = self._get_workdir()
        hess_file = os.path.join(d, 'hessian')
        if os.path.exists(hess_file):
            os.remove(hess_file)
        xyz = os.path.join(d, 'hess.xyz')
        self._write_xyz(xyz, symbols, positions)
        # 注意: 多线程 OpenBLAS 会刷巨量 warning, 输出重定向到文件而不是内存
        env = dict(os.environ,
                   OMP_NUM_THREADS=str(self.n_threads),
                   MKL_NUM_THREADS=str(self.n_threads),
                   OPENBLAS_NUM_THREADS=str(self.n_threads))
        cmd = [self.xtb_bin, 'hess.xyz', '--gfn', str(self.gfn),
               '-c', str(q), '-u', str(uhf), '--hess'] + self.extra_args
        with open(os.path.join(d, 'hess.out'), 'w') as fo, \
             open(os.path.join(d, 'hess.err'), 'w') as fe:
            r = subprocess.run(cmd, cwd=d, stdout=fo, stderr=fe,
                               env=env, timeout=timeout or max(self.timeout, 14400))
        if not os.path.exists(hess_file):
            def _tail(p):
                try:
                    return open(p, errors='ignore').read()[-2000:]
                except OSError:
                    return ''
            raise RuntimeError('xtb --hess 失败 (exit %d)\n%s\n%s'
                               % (r.returncode,
                                  _tail(os.path.join(d, 'hess.out')),
                                  _tail(os.path.join(d, 'hess.err'))))
        vals = [float(x) for x in open(hess_file).read().split()[1:]]
        n = 3 * len(symbols)
        if len(vals) != n * n:
            raise ValueError('hessian 文件大小不对: %d != %d' % (len(vals), n * n))
        H = np.array(vals, dtype=np.float64).reshape(n, n)
        return 0.5 * (H + H.T)


# -------------------------------------------------------------------
# iEIP 层: 与 MlpCalculator.Gaussian09 同接口
# -------------------------------------------------------------------
class XtbCalculator(Gaussian09):
    """iEIP 用的 xTB 计算器 (接口与 MlpCalculator.Gaussian09 一致)。

    Parameters
    ----------
    charge : int   默认总电荷 (会被 xyz 注释行 / iEIP CLI 覆盖)
    spin : int     默认自旋多重度 (2 = 双线态 → xtb -u 1)
    gfn : int      GFN 级别 (默认 2)
    n_threads : int  xtb 线程数 (默认取 XTB_THREADS 或 1)
    extra_args : list  追加给 xtb 的参数 (如 ['--acc', '0.5'])
    """

    def __init__(self, model='xtb', model_path=None, device='cpu',
                 charge=0, spin=1, gfn=2, n_threads=None,
                 extra_args=None, timeout=3600, reuse_restart=True):
        self._xtb_kw = dict(gfn=gfn, n_threads=n_threads,
                            extra_args=extra_args, timeout=timeout,
                            reuse_restart=reuse_restart)
        # 复用 Gaussian09.__init__ 的存储/解析设置, 模型检查走本类的 _check_deps
        super().__init__(model='xtb', model_path=model_path, device=device,
                         charge=charge, spin=spin)

    def _check_deps(self):
        from MlpCalculator import _ASE_AVAILABLE
        if not _ASE_AVAILABLE:
            raise ImportError('ASE 是必需依赖 (pip install ase)')
        xtb_bin = resolve_xtb_bin()
        if not (os.path.isfile(xtb_bin) and os.access(xtb_bin, os.X_OK)):
            raise FileNotFoundError('xtb 可执行文件不存在或不可执行: %s '
                                    '(可用 XTB_BIN 环境变量指定)' % xtb_bin)

    def _load_model(self):
        if self._calculator is not None:
            return
        xtb_bin = resolve_xtb_bin()
        print('[XtbCalculator] 使用 xtb: %s (GFN%d, threads=%s)' %
              (xtb_bin, self._xtb_kw['gfn'],
               self._xtb_kw['n_threads'] or os.environ.get('XTB_THREADS', '1')))
        self._calculator = XtbASECalculator(
            owner=self, xtb_bin=xtb_bin, charge=self.charge,
            uhf=max(self.multiplicity - 1, 0), **self._xtb_kw)
        print('[XtbCalculator] ready.')

    # ------------------------------------------------------------------
    # Hessian — 与 MlpCalculator.numerical_hessian 相同的 "code 单位" 约定
    # ------------------------------------------------------------------
    # 历史坑: MlpCalculator.numerical_hessian 换算少乘 eV→Hartree 因子, 返回值
    # = 真值(Eh/bohr²) × 27.211386。iEIP 里那套 /Bohr2Angs² 的换算正是依赖这个
    # 约定(见 iEIP_mlp.py run_TS_search 的"单位说明")。这里返回同样缩放的值,
    # 保证下游公式不改也能得到正确的 eV/Å²。
    def _hess_code_units(self, symbols, positions):
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        H_true = self._calculator.run_hessian(symbols, pos)
        return H_true * EV_PER_EH

    def compute_hessian(self, atoms):
        """数值 Hessian (code 单位), 供 run_TS_search 的 _spectrum 使用。"""
        self._load_model()
        return self._hess_code_units(atoms.get_chemical_symbols(),
                                     atoms.get_positions())

    def get_hess_fchk(self, fchk_name):
        """与 MlpCalculator.Gaussian09.get_hess_fchk 同接口, 但用 xtb --hess。"""
        self._load_model()
        if self._last_coord is None:
            raise RuntimeError('没有存下的坐标, 先调 generate_input()/run()')
        H = self._hess_code_units(self._last_elements, self._last_coord)
        hess_path = fchk_name[:-7] + '.hess_mlp'
        np.savetxt(hess_path, H)
        print('[XtbCalculator] Hessian 完成: shape=%s -> %s' % (str(H.shape), hess_path))
        return H


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('用法: python3 XtbCalculator.py <struct.xyz> [charge] [spin]')
        sys.exit(1)
    f = sys.argv[1]
    q = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    s = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    calc = XtbCalculator(charge=q, spin=s)
    calc.init_input(f)
    calc._load_model()
    els = calc.elements
    coords = calc.coord.reshape(-1, 3)
    atoms = calc._get_ase_atoms(els, coords)
    e_ev = atoms.get_potential_energy()
    f_ev = atoms.get_forces()
    print('E = %.10f eV (%.10f Eh)' % (e_ev, e_ev / EV_PER_EH))
    print('max|F| = %.6f eV/A' % np.abs(f_ev).max())
