#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""引擎冒烟测试 — 在一台新机器上验证 iEIP 的某个后端能否端到端工作。

对水分子依次跑完 iEIP 实际使用的整条计算器接口:
    init_input → generate_input(force) → run → check_termnation
    → get_energy → get_force_fchk → generate_input(freq) → run → get_hess_fchk
逐步打印 PASS/FAIL 与耗时。移植到新服务器后, 先跑这个再上生产。

用法:
    python3 test_engine.py --engine {uma,mace,xtb,orca,g09,g16} [选项]
    python3 test_engine.py --engine all --skip-missing     # 体检模式

常用选项:
    --charge N --spin M     电荷/多重度 (默认 0 1)
    --model-path PATH       UMA/MACE 模型文件
    --gauss-bin PATH        Gaussian 主程序 (g09/g16)
    --orca-bin PATH         ORCA 主程序
    --no-hess               跳过 Hessian (freq 作业较贵时用)
    --dir WORKDIR           工作目录 (默认在临时目录里跑, 结束后删除)
    --keep                  保留工作目录
    --dry-run               只检查环境 + 生成输入文件, 不执行任何计算
    --parse-only DIR        跳过计算, 直接解析 DIR 里已有的输出文件
                            (本机没有 G16 时, 可用 G09 的产物验证 G16 的解析路径)

引擎 → 目录 → 输入格式:
    uma / mace / xtb   →  iEIP/        .xyz   (快驱动, 需要 MLP 环境)
    orca               →  iEIP/        .inp   (ORCA 版驱动)
    g09 / g16          →  iEIP-gauss/  .gjf   (Gaussian 版驱动)
"""
import argparse
import importlib
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# ---------------------------------------------------------------------------
# 引擎表: 代码目录 / 模块 / 类 / 输入格式 / 输出与梯度文件后缀
# ---------------------------------------------------------------------------
ENGINES = {
    'uma':  dict(pkg='iEIP', module='MlpCalculator', cls='Gaussian09',
                 fmt='xyz', ext_in='.xyz', ext_out='.out', ext_grad='.engrad',
                 fast=True),
    'mace': dict(pkg='iEIP', module='MlpCalculator', cls='Gaussian09',
                 fmt='xyz', ext_in='.xyz', ext_out='.out', ext_grad='.engrad',
                 fast=True),
    'xtb':  dict(pkg='iEIP', module='XtbCalculator', cls='XtbCalculator',
                 fmt='xyz', ext_in='.xyz', ext_out='.out', ext_grad='.engrad',
                 fast=True),
    'orca': dict(pkg='iEIP', module='Orca', cls='Gaussian09',
                 fmt='orca', ext_in='.inp', ext_out='.out', ext_grad='.engrad',
                 fast=False),
    'g09':  dict(pkg='iEIP-gauss', module='Gaussian09', cls='Gaussian09',
                 fmt='gaussian', ext_in='.gjf', ext_out='.log', ext_grad='.fchk',
                 fast=False),
    'g16':  dict(pkg='iEIP-gauss', module='Gaussian09', cls='Gaussian09',
                 fmt='gaussian', ext_in='.gjf', ext_out='.log', ext_grad='.fchk',
                 fast=False),
}

WATER = [('O', 0.000000, 0.000000, 0.117300),
         ('H', 0.000000, 0.757200, -0.469200),
         ('H', 0.000000, -0.757200, -0.469200)]


# ---------------------------------------------------------------------------
# 输入模板
# ---------------------------------------------------------------------------
def write_template(fmt, path, charge, spin):
    with open(path, 'w') as f:
        if fmt == 'gaussian':
            f.write('%mem=2GB\n%nprocshared=2\n'
                    '#p force nosymm hf/sto-3g\n\nwater smoke test\n\n')
            f.write('%d %d\n' % (charge, spin))
            for e, x, y, z in WATER:
                f.write('%-2s %14.8f %14.8f %14.8f\n' % (e, x, y, z))
            f.write('\n')
        elif fmt == 'orca':
            f.write('! HF STO-3G EnGrad NoSym\n%pal nprocs 2 end\n%maxcore 2000\n\n')
            f.write('* xyz %d %d\n' % (charge, spin))
            for e, x, y, z in WATER:
                f.write('%-2s %16.8f %16.8f %16.8f\n' % (e, x, y, z))
            f.write('*\n\n')
        else:  # xyz
            f.write('3\ncharge=%d spin=%d\n' % (charge, spin))
            for e, x, y, z in WATER:
                f.write('%-2s %16.8f %16.8f %16.8f\n' % (e, x, y, z))


# ---------------------------------------------------------------------------
# 步骤执行器
# ---------------------------------------------------------------------------
class Runner:
    def __init__(self, engine, workdir, args):
        self.engine = engine
        self.spec = ENGINES[engine]
        self.workdir = workdir
        self.args = args
        self.results = []
        os.makedirs(workdir, exist_ok=True)

    def step(self, name, fn):
        t0 = time.time()
        try:
            detail = fn()
            self.results.append((name, True, time.time() - t0, detail or ''))
            print('  [PASS] %-22s %6.2fs  %s' % (name, time.time() - t0, detail or ''))
            return True
        except Exception as ex:
            self.results.append((name, False, time.time() - t0, repr(ex)))
            print('  [FAIL] %-22s %6.2fs  %s' % (name, time.time() - t0, ex))
            return False

    # ---- 环境准备 ----
    def build_calculator(self):
        pkg_dir = os.path.join(REPO, self.spec['pkg'])
        if not os.path.isdir(pkg_dir):
            raise RuntimeError('代码目录不存在: %s' % pkg_dir)
        if pkg_dir not in sys.path:
            sys.path.insert(0, pkg_dir)
        mod = importlib.import_module(self.spec['module'])
        cls = getattr(mod, self.spec['cls'])
        kw = {}
        if self.engine in ('uma', 'mace'):
            kw['model'] = self.engine
            if self.args.model_path:
                kw['model_path'] = self.args.model_path
            kw['device'] = self.args.device
        elif self.engine == 'xtb':
            kw['charge'] = self.args.charge
            kw['spin'] = self.args.spin
        elif self.engine in ('g09', 'g16'):
            kw['gauss_bin'] = self.resolve_gauss_bin()
        elif self.engine == 'orca':
            if self.args.orca_bin:
                os.environ['ORCA_BIN'] = self.args.orca_bin
        return cls(**kw)

    def resolve_gauss_bin(self):
        """g09/g16: --gauss-bin > GAUSS_BIN > PATH > 常见安装路径。"""
        cands = [self.args.gauss_bin, os.environ.get('GAUSS_BIN'),
                 shutil.which(self.engine),
                 '/opt/%s/%s' % (self.engine, self.engine)]
        for c in cands:
            if c and os.path.isfile(c) and os.access(c, os.X_OK):
                return c
        if self.args.dry_run or self.args.parse_only:
            # dry-run / parse-only 本来就不执行二进制, 允许缺
            print('       (提示: 本机没找到 %s, dry-run/parse-only 模式继续; '
                  '真跑请 export GAUSS_BIN=/path/to/%s)' % (self.engine, self.engine))
            return self.engine
        raise RuntimeError(
            "找不到 %s 可执行文件 (%s)。请装好后指定:\n"
            "        export GAUSS_BIN=/path/to/%s   然后重跑" % (self.engine, self.spec['fmt'], self.engine))

    def run_all(self):
        print('=== 引擎 %s (%s, 输入 %s) ===' % (self.engine, self.spec['module'], self.spec['fmt']))
        os.chdir(self.workdir)

        calc = None

        def _build():
            nonlocal calc
            calc = self.build_calculator()
            binfo = getattr(calc, 'gauss_bin', None) or getattr(calc, 'xtb_bin', None) \
                or os.environ.get('ORCA_BIN', 'PATH 上的 orca')
            return '二进制/模型: %s' % binfo

        if not self.step('环境+构造计算器', _build):
            return False

        in_name = 'water' + self.spec['ext_in']
        if not self.args.parse_only:
            self.step('写输入模板', lambda: write_template(self.spec['fmt'], in_name,
                                                          self.args.charge, self.args.spin) or in_name)

        def _init():
            calc.init_input(in_name)
            n = len(calc.elements)
            return 'elements=%s charge=%s spin=%s natoms=%d' % (
                calc.elements, getattr(calc, 'charge', '?'),
                getattr(calc, 'multiplicity', '?'), n)
        if not self.args.parse_only and not self.step('init_input', _init):
            return False

        base = 'force_test'
        gjf = base + self.spec['ext_in']

        if not self.args.parse_only:
            def _gen():
                calc.generate_input(calc.elements, calc.coord, gjf)
                route = [l.strip() for l in open(gjf) if '#' in l or l.startswith('!')]
                return '路由: %s' % (route[0][:70] if route else '?')
            if not self.step('generate_input(force)', _gen):
                return False

        if self.args.dry_run:
            print('  [ --dry-run ] 不执行计算; 输入文件在 %s' % self.workdir)
            return True

        out = base + self.spec['ext_out']
        grad = base + self.spec['ext_grad']

        if not self.args.parse_only:
            if not self.step('run()', lambda: calc.run(gjf) or out):
                return False
            if not self.step('check_termnation', lambda: 'ok' if calc.check_termnation(out) else
                             (_ for _ in ()).throw(RuntimeError('计算未正常结束 (看 %s)' % out))):
                return False

        if not self.step('get_energy', lambda: 'E = %.8f Hartree' % calc.get_energy(out)):
            return False

        def _grad():
            g = calc.get_force_fchk(grad)
            return 'shape=%s max|g|=%.3e Eh/bohr' % (getattr(g, 'shape', '?'),
                                                     float(abs(g).max()) if hasattr(g, 'max') else -1)
        if not self.step('get_force_fchk', _grad):
            return False

        if self.args.no_hess:
            print('  [ --no-hess ] 跳过 Hessian')
            return True

        fbase = 'freq_test'
        fgjf = fbase + self.spec['ext_in']
        fout = fbase + self.spec['ext_out']
        fgrad = fbase + self.spec['ext_grad']

        if not self.args.parse_only:
            if not self.step('generate_input(freq)', lambda: calc.generate_input(
                    calc.elements, calc.coord, fgjf, type='freq') or fgjf):
                return False
            if not self.step('run() [freq]', lambda: calc.run(fgjf) or fout):
                return False

        def _hess():
            H = calc.get_hess_fchk(fgrad)
            return 'shape=%s sym=%.1e' % (H.shape, abs(H - H.T).max())
        self.step('get_hess_fchk', _hess)
        return True


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(add_help=True, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--engine', required=True, help='uma|mace|xtb|orca|g09|g16|all')
    ap.add_argument('--charge', type=int, default=0)
    ap.add_argument('--spin', type=int, default=1)
    ap.add_argument('--model-path', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--gauss-bin', default=None)
    ap.add_argument('--orca-bin', default=None)
    ap.add_argument('--dir', default=None)
    ap.add_argument('--keep', action='store_true')
    ap.add_argument('--no-hess', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--parse-only', nargs='?', const='.', default=None,
                    metavar='DIR', help='跳过计算, 解析 DIR 里已有的输出 (默认当前目录)')
    ap.add_argument('--skip-missing', action='store_true',
                    help='--engine all 时, 缺依赖的引擎跳过而不算失败')
    args = ap.parse_args()

    engines = list(ENGINES) if args.engine == 'all' else [args.engine]
    for e in engines:
        if e not in ENGINES:
            raise SystemExit('未知引擎 %s (可选: %s, all)' % (e, '|'.join(ENGINES)))

    summary = []
    for eng in engines:
        workdir = args.dir or os.path.join(
            '/tmp', 'eip_smoke_%s_%d' % (eng, int(time.time())))
        if args.parse_only:
            workdir = os.path.abspath(args.parse_only)
        runner = Runner(eng, workdir, args)
        try:
            ok = runner.run_all()
        except Exception as ex:
            ok = False
            print('  [FAIL] 引擎初始化: %s' % ex)
        missing = (not ok) and any(not r[1] for r in runner.results) and \
            any(('FileNotFoundError' in r[3] or '找不到' in r[3]) for r in runner.results if not r[1])
        summary.append((eng, ok, workdir, missing))
        if not args.keep and not args.parse_only and os.path.isdir(workdir):
            if ok or not missing:
                shutil.rmtree(workdir, ignore_errors=True)
        print('')

    print('=' * 66)
    print('%-8s %-8s %s' % ('引擎', '结果', '工作目录/说明'))
    for eng, ok, workdir, missing in summary:
        mark = 'PASS' if ok else ('SKIP(缺依赖)' if missing and args.skip_missing else 'FAIL')
        print('%-8s %-8s %s' % (eng, mark, workdir))
    bad = [s for s in summary if not s[1] and not (s[3] and args.skip_missing)]
    print('=' * 66)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
