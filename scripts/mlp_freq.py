#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 MLP（UMA / MACE / xtb）算**数值频率**（谐振近似），验证驻点性质。

0 个虚频 = 极小点；1 个虚频 = 一阶鞍点（TS）；≥2 = 高阶鞍点。
和 iEIP 内部的频率检查用同一套约定（Hessian 存“code 单位”，详见下），
所以产出的 <名字>.hess_mlp 可以直接喂给 scripts/mlp_hess_to_orca.py。

用法:
    python3 mlp_freq.py structure.xyz [选项]

选项:
    --engine uma|mace|xtb   后端 (默认 uma)
    --charge N --spin M     覆盖电荷/多重度 (默认读 xyz 第二行)
    --delta 0.005           有限差分步长 Å
    --model-path PATH / --device cpu|cuda
    --save-hess FILE        保存 Hessian (默认 <名字>.hess_mlp)
    --all                   打印全部 3N 个频率 (默认只打印摘要)
    --top N                 摘要里打印最低的 N 个模 (默认 12)
    --opt                   先 BFGS 优化再算频率 (仅极小点用; TS 验证不要加)
    --fmax F                BFGS 收敛判据, eV/Å (默认 0.005)

产物: <名字>_freq.txt (完整频率表), <名字>.hess_mlp (Hessian, code 单位),
      <名字>_opt.xyz (仅 --opt), <名字>.mode-<n>.xyz (虚频模的动画轨迹),
      <名字>.hess_partial.npz (断点续算进度, 正常结束自动删除)

成本: 数值 Hessian 需要 6N 次力评估。实测 (mlp_eip, CPU, 2026-10-14):
      22 原子 0.4 s/次 ≈ 1 分钟; 132 原子 3 s/次 ≈ 35 分钟
      (100 原子空载 4 线程约 20-25 分钟, 机器负载重时再多 ~1.5×)。
      **线程数别超过空闲核数** —— 负载机器上给 8 线程会剧烈变慢
      (实测 104 原子: 4 线程 3.1 s/次 vs 8 线程 42 s/次, 慢 13×)。
      中断后重跑会自动从 <名字>.hess_partial.npz 续算。
      (xtb 后端有解析 Hessian 通路, 快得多)
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'iEIP'))

BOHR2ANGS = 0.529177249
# eV/Å²/amu → cm⁻¹:  1/(2πc)·sqrt(1 eV/Å² / 1 amu)
#   = sqrt(1.602176634e-19 / 1e-20 / 1.66053906660e-27) / (2π · 2.99792458e10)
EV_A2_AMU_TO_CM = 521.4708
IMAG_THRESHOLD = -0.01      # eV/Å², 判虚频 (与 iEIP_mlp.py 的约定一致)
ZPE_EV_PER_CM = 1.239841984e-4   # h·c: 每 cm⁻¹ 的 eV 数 (ZPE = Σ ½hν)


def build_calculator(args):
    if args.engine == 'xtb':
        from XtbCalculator import XtbCalculator
        return XtbCalculator(charge=args.charge, spin=args.spin)
    from MlpCalculator import Gaussian09
    return Gaussian09(model=args.engine, model_path=args.model_path,
                      device=args.device, charge=args.charge, spin=args.spin)


def numerical_hessian_progress(atoms, ase_calc, delta, label='Hessian',
                               resume_path=None):
    """数值 Hessian (中央差分梯度) —— 与 MlpCalculator.numerical_hessian 同样的
    "code 单位"约定 (= 真实 Hartree/Bohr² × 27.2114), 但带进度输出。

    换算: H[eV/Å²] = H_code / Bohr2Angs²

    resume_path: 若给出, 每 10 列把已完成部分存进该文件; 重跑时若存在且
    原子数/步长一致, 自动从断点续算 (正常结束后删除该文件)。
    """
    work = atoms.copy()
    work.calc = ase_calc
    coords0 = work.get_positions().copy()
    ndim = 3 * len(work)
    angs2bohr = 1.0 / BOHR2ANGS
    H = np.zeros((ndim, ndim))
    start_col = 0
    if resume_path and os.path.exists(resume_path):
        try:
            data = np.load(resume_path)
            if (data['H'].shape == (ndim, ndim)
                    and abs(float(data['delta']) - delta) < 1e-12):
                H = data['H']
                start_col = int(data['k'])
                print('%s: 检测到断点, 从第 %d/%d 列继续 (%s)'
                      % (label, start_col, ndim, resume_path))
            else:
                print('%s: 断点文件与当前计算不匹配, 忽略并重算' % label)
        except Exception as e:
            print('%s: 断点文件读取失败 (%s), 忽略并重算' % (label, e))
    t0 = time.time()
    print('%s: %d 原子 → %d 次位移 / %d 次力评估 ...' % (label, len(work), ndim, 2 * ndim))
    for i in range(start_col, ndim):
        a, c = divmod(i, 3)
        for sign, slot in ((+1, 'fwd'), (-1, 'bwd')):
            pos = coords0.copy()
            pos[a, c] += sign * delta
            work.set_positions(pos)
            g = -np.asarray(work.get_forces()).flatten() * BOHR2ANGS   # → Hartree/Bohr
            if sign > 0:
                g_fwd = g
            else:
                g_bwd = g
        H[:, i] = (g_fwd - g_bwd) / (2.0 * delta * angs2bohr)
        work.set_positions(coords0)
        done = i + 1 - start_col
        if (i + 1) % max(1, ndim // 10) == 0 or i + 1 == ndim:
            el = time.time() - t0
            print('  %3d%%  (%d/%d, 已用 %.1f min, 预计还需 %.1f min)'
                  % (100 * (i + 1) / ndim, i + 1, ndim, el / 60,
                     el / 60 * (ndim - i - 1) / max(done, 1)))
        if resume_path and ((i + 1) % 10 == 0 or i + 1 == ndim):
            np.savez(resume_path, H=H, k=i + 1, delta=delta)
    if resume_path and os.path.exists(resume_path):
        os.remove(resume_path)
    return 0.5 * (H + H.T)


def write_mode_traj(fname, atoms, eigvec, nimages=30, amp=0.5):
    """把质量加权本征矢转回笛卡尔位移, 写成多帧 xyz 动画 (看虚频模怎么动)。

    x(k) = x0 + sin(2πk/n) · d,  d 归一化到最大位移 amp Å。
    """
    m = np.repeat(atoms.get_masses(), 3)
    d = (eigvec / np.sqrt(m)).reshape(-1, 3)       # 质量加权 → 笛卡尔方向
    mx = np.abs(d).max()
    if mx > 0:
        d = d / mx * amp
    syms = atoms.get_chemical_symbols()
    pos = atoms.get_positions()
    with open(fname, 'w') as fh:
        for k in range(nimages):
            s = np.sin(2.0 * np.pi * k / nimages)
            fh.write('%d\nmode displacement step %d\n' % (len(atoms), k))
            for sym, p, dd in zip(syms, pos, d):
                fh.write('%s %12.6f %12.6f %12.6f\n'
                         % (sym, p[0] + s * dd[0], p[1] + s * dd[1], p[2] + s * dd[2]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('xyz')
    ap.add_argument('--engine', default='uma', choices=['uma', 'mace', 'xtb'])
    ap.add_argument('--charge', type=int, default=None)
    ap.add_argument('--spin', type=int, default=None)
    ap.add_argument('--delta', type=float, default=0.005)
    ap.add_argument('--model-path', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--save-hess', default=None)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--top', type=int, default=12)
    ap.add_argument('--opt', action='store_true',
                    help='先 BFGS 优化到 --fmax 再算频率 (仅极小点; TS 验证不要加)')
    ap.add_argument('--fmax', type=float, default=0.005,
                    help='BFGS 收敛判据 eV/Å (默认 0.005)')
    args = ap.parse_args()

    from MlpCalculator import parse_xyz
    els, coords, q_file, s_file = parse_xyz(args.xyz)
    args.charge = q_file if args.charge is None else args.charge
    args.spin = s_file if args.spin is None else args.spin
    tag = os.path.basename(args.xyz).rsplit('.', 1)[0]

    print('==============================================')
    print('  MLP 数值频率')
    print('  结构: %s  (%d 原子)' % (args.xyz, len(els)))
    print('  后端: %s   电荷=%d 多重度=%d   步长 %.3f Å'
          % (args.engine, args.charge, args.spin, args.delta))
    print('==============================================')

    calc = build_calculator(args)
    atoms = calc._get_ase_atoms(els, np.asarray(coords))

    if args.opt:
        from ase.io import write as ase_write
        from ase.optimize import BFGS
        t0 = time.time()
        BFGS(atoms, logfile=None).run(fmax=args.fmax)
        opt_xyz = '%s_opt.xyz' % tag
        ase_write(opt_xyz, atoms)
        print('已优化到 fmax=%.4f eV/Å (%.1f s), 优化后结构: %s'
              % (args.fmax, time.time() - t0, opt_xyz))

    e0 = atoms.get_potential_energy()
    f0 = np.asarray(atoms.get_forces())
    print('几何: E = %.6f eV, fmax = %.4f eV/Å' % (e0, np.abs(f0).max()))

    # xtb 后端用自带的解析 Hessian (零模干净); 其余走梯度有限差分
    compute = getattr(calc, 'compute_hessian', None)
    if compute is not None:
        print('使用 %s 自带的 Hessian 通路 ...' % args.engine)
        H_code = compute(atoms)
    else:
        H_code = numerical_hessian_progress(
            atoms, calc._calculator, args.delta,
            resume_path='%s.hess_partial.npz' % tag)

    hess_out = args.save_hess or ('%s.hess_mlp' % tag)
    np.savetxt(hess_out, H_code)
    print('Hessian 已存: %s (code 单位, 可直接喂 mlp_hess_to_orca.py)' % hess_out)

    # ---- code 单位 → eV/Å² → 质量加权 → cm⁻¹ -----------------------------
    H_ev = 0.5 * (H_code + H_code.T) / BOHR2ANGS ** 2
    m_coord = np.repeat(atoms.get_masses(), 3)     # 每个笛卡尔自由度一个质量
    mm = np.sqrt(np.outer(m_coord, m_coord))       # (3N, 3N) 质量权重
    lam, vecs = np.linalg.eigh(H_ev / mm)          # eV/Å²/amu, 升序, 带本征矢
    freqs = np.sign(lam) * EV_A2_AMU_TO_CM * np.sqrt(np.abs(lam))
    # 谐振近似零点能 (只用实频; 平动/转动 ~0 不影响)
    zpe_ev = 0.5 * float(freqs[freqs > 0].sum()) * ZPE_EV_PER_CM

    n_imag = int((lam < IMAG_THRESHOLD).sum())
    lines = []
    for i, (f, l) in enumerate(zip(freqs, lam)):
        lines.append('%4d  %12.2f  %14.6e  %s' % (i + 1, f, l, '虚频' if l < IMAG_THRESHOLD else ''))
    with open('%s_freq.txt' % tag, 'w') as fh:
        fh.write('# %s  MLP(%s) 数值频率, 谐振近似\n' % (args.xyz, args.engine))
        fh.write('# mode  freq(cm^-1)   eigenvalue(eV/A^2/amu)\n')
        fh.write('\n'.join(lines) + '\n')
        fh.write('# 虚频数 (λ < %.2f eV/Å²): %d\n' % (IMAG_THRESHOLD, n_imag))

    # 虚频模动画 (看反应坐标/翻转方向怎么动)
    for i, l in enumerate(lam):
        if l < IMAG_THRESHOLD:
            fname = '%s.mode-%d.xyz' % (tag, i + 1)
            write_mode_traj(fname, atoms, vecs[:, i])
            print('虚频模动画: %s  (freq %.1f cm^-1)' % (fname, freqs[i]))

    print('----------------------------------------------')
    nzero = 5 if len(els) == 2 else 6               # 线性分子 5 个平动转动模
    print('(最低 %d 个模是平动/转动, 理论值为 0; 因数值 Hessian 的噪声, 一般落在'
          ' ±50 cm⁻¹ 内 —— 判虚频用阈值 λ < %.2f eV/Å², 不受这个噪声影响)' % (nzero, IMAG_THRESHOLD))
    if args.all:
        print('全部 %d 个模:' % len(freqs))
        for ln in lines:
            print('  ' + ln)
    else:
        nlow = min(args.top, len(freqs))
        print('最低 %d 个模:' % nlow)
        for ln in lines[:nlow]:
            print('  ' + ln)
    imag = [ln for ln in lines if ln.endswith('虚频')]
    if imag:
        print('虚频模:')
        for ln in imag:
            print('  ' + ln)
    print('----------------------------------------------')
    print('虚频数: %d    (0=极小点, 1=一阶鞍点/TS, ≥2=高阶鞍点)' % n_imag)
    print('ZPE (谐振): %.4f eV = %.2f kcal/mol = %.6f hartree'
          % (zpe_ev, zpe_ev * 23.060548867, zpe_ev / 27.211386245988))
    print('完整频率表: %s_freq.txt' % tag)
    if n_imag == 0 and np.abs(f0).max() > 0.05:
        print('提示: 无虚频但残余力 %.3f eV/Å 较大 —— 先优化到 fmax<0.02 再算频率'
              % np.abs(f0).max())


if __name__ == '__main__':
    main()
