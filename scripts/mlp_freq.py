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

产物: <名字>_freq.txt (完整频率表), <名字>.hess_mlp (Hessian, code 单位)

成本: 数值 Hessian 需要 6N 次力评估。100 原子 ≈ 600 次 ≈ 4 线程 20-25 分钟
      (xtb 后端有解析 Hessian 通路, 快得多)。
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


def build_calculator(args):
    if args.engine == 'xtb':
        from XtbCalculator import XtbCalculator
        return XtbCalculator(charge=args.charge, spin=args.spin)
    from MlpCalculator import Gaussian09
    return Gaussian09(model=args.engine, model_path=args.model_path,
                      device=args.device, charge=args.charge, spin=args.spin)


def numerical_hessian_progress(atoms, ase_calc, delta, label='Hessian'):
    """数值 Hessian (中央差分梯度) —— 与 MlpCalculator.numerical_hessian 同样的
    "code 单位"约定 (= 真实 Hartree/Bohr² × 27.2114), 但带进度输出。

    换算: H[eV/Å²] = H_code / Bohr2Angs²
    """
    work = atoms.copy()
    work.calc = ase_calc
    coords0 = work.get_positions().copy()
    ndim = 3 * len(work)
    angs2bohr = 1.0 / BOHR2ANGS
    H = np.zeros((ndim, ndim))
    t0 = time.time()
    print('%s: %d 原子 → %d 次位移 / %d 次力评估 ...' % (label, len(work), ndim, 2 * ndim))
    for i in range(ndim):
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
        if (i + 1) % max(1, ndim // 10) == 0 or i + 1 == ndim:
            el = time.time() - t0
            print('  %3d%%  (%d/%d, 已用 %.1f min, 预计共 %.1f min)'
                  % (100 * (i + 1) / ndim, i + 1, ndim, el / 60,
                     el / 60 * ndim / (i + 1)))
    return 0.5 * (H + H.T)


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
    e0 = atoms.get_potential_energy()
    f0 = np.asarray(atoms.get_forces())
    print('几何: E = %.6f eV, fmax = %.4f eV/Å' % (e0, np.abs(f0).max()))

    # xtb 后端用自带的解析 Hessian (零模干净); 其余走梯度有限差分
    compute = getattr(calc, 'compute_hessian', None)
    if compute is not None:
        print('使用 %s 自带的 Hessian 通路 ...' % args.engine)
        H_code = compute(atoms)
    else:
        H_code = numerical_hessian_progress(atoms, calc._calculator, args.delta)

    hess_out = args.save_hess or ('%s.hess_mlp' % tag)
    np.savetxt(hess_out, H_code)
    print('Hessian 已存: %s (code 单位, 可直接喂 mlp_hess_to_orca.py)' % hess_out)

    # ---- code 单位 → eV/Å² → 质量加权 → cm⁻¹ -----------------------------
    H_ev = 0.5 * (H_code + H_code.T) / BOHR2ANGS ** 2
    m_coord = np.repeat(atoms.get_masses(), 3)     # 每个笛卡尔自由度一个质量
    mm = np.sqrt(np.outer(m_coord, m_coord))       # (3N, 3N) 质量权重
    lam = np.linalg.eigvalsh(H_ev / mm)            # eV/Å²/amu
    freqs = np.sign(lam) * EV_A2_AMU_TO_CM * np.sqrt(np.abs(lam))

    n_imag = int((lam < IMAG_THRESHOLD).sum())
    lines = []
    for i, (f, l) in enumerate(zip(freqs, lam)):
        lines.append('%4d  %12.2f  %14.6e  %s' % (i + 1, f, l, '虚频' if l < IMAG_THRESHOLD else ''))
    with open('%s_freq.txt' % tag, 'w') as fh:
        fh.write('# %s  MLP(%s) 数值频率, 谐振近似\n' % (args.xyz, args.engine))
        fh.write('# mode  freq(cm^-1)   eigenvalue(eV/A^2/amu)\n')
        fh.write('\n'.join(lines) + '\n')
        fh.write('# 虚频数 (λ < %.2f eV/Å²): %d\n' % (IMAG_THRESHOLD, n_imag))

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
    print('完整频率表: %s_freq.txt' % tag)
    if n_imag == 0 and np.abs(f0).max() > 0.05:
        print('提示: 无虚频但残余力 %.3f eV/Å 较大 —— 先优化到 fmax<0.02 再算频率'
              % np.abs(f0).max())


if __name__ == '__main__':
    main()
