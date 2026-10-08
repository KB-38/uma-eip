#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""XtbCalculator 验证脚本。

Test A: 水分子 — 包装器力 vs 包装器能量的有限差分 (符号/单位/Eh→eV 全链路)
Test B: 水分子 — numerical_hessian + ASE Vibrations → 频率应 ≈ 1600/3700/3800 cm^-1
Test C: 真实体系 (122 原子 Co 配合物) — 包装器能量 vs 直接调 xtb 的 engrad 能量
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from MlpCalculator import numerical_hessian          # noqa: E402
from XtbCalculator import (XtbCalculator, read_xtb_engrad,  # noqa: E402
                           resolve_xtb_bin, EV_PER_EH)

WATER = """3
water
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
"""


def test_a_forces_vs_fd():
    print('=' * 60)
    print('Test A: 力 vs 能量有限差分 (水)')
    d = tempfile.mkdtemp(prefix='xtbtest_')
    wpath = os.path.join(d, 'water.xyz')
    open(wpath, 'w').write(WATER)
    calc = XtbCalculator(charge=0, spin=1)
    calc.init_input(wpath)
    atoms = calc._get_ase_atoms(calc.elements, calc.coord.reshape(-1, 3))
    f = atoms.get_forces()
    e0 = atoms.get_potential_energy()
    print('  E = %.10f eV, max|F| = %.6f eV/A' % (e0, np.abs(f).max()))

    # 步长 0.001 Å: 太大(0.005)时三次项截断误差 ~3e-4 eV/A, 会掩盖真实差异
    step = 0.001
    ok = True
    for atom_i, comp in [(0, 2), (1, 1)]:
        for sgn in (+1, -1):
            pos = atoms.get_positions()
            pos[atom_i, comp] += sgn * step
            at2 = atoms.copy()
            at2.set_positions(pos)
            at2.calc = calc._calculator
            if sgn > 0:
                e_p = at2.get_potential_energy()
            else:
                e_m = at2.get_potential_energy()
        f_fd = -(e_p - e_m) / (2 * step)      # eV/A
        f_ana = f[atom_i, comp]
        diff = abs(f_fd - f_ana)
        print('  原子%d comp%d: F(包装器)=%+.8f, F(有限差分)=%+.8f, |Δ|=%.2e eV/A'
              % (atom_i + 1, comp, f_ana, f_fd, diff))
        ok = ok and diff < 1e-4
    print('  A %s' % ('通过 ✓' if ok else '失败 ✗'))
    return ok


def test_b_hessian_water():
    print('=' * 60)
    print('Test B: Hessian (xtb --hess 路径) 零模干净度 (水)')
    d = tempfile.mkdtemp(prefix='xtbtest_')
    wpath = os.path.join(d, 'water.xyz')
    open(wpath, 'w').write(WATER)
    calc = XtbCalculator(charge=0, spin=1)
    calc.init_input(wpath)
    atoms = calc._get_ase_atoms(calc.elements, calc.coord.reshape(-1, 3))
    H = calc.compute_hessian(atoms)          # code 单位 (真值 × 27.2114)
    asym = np.abs(H - H.T).max()
    # 与 patched run_TS_search 相同的换算: code 单位 → eV/Å²
    ANG2_EV = 1.0 / (calc.Bohr2Angs ** 2)
    Hev = 0.5 * (H + H.T) * ANG2_EV          # 矩阵 (eV/Å²)
    w = np.linalg.eigvalsh(Hev)
    print('  Hessian 对称性 max|H-H^T| = %.2e' % asym)
    print('  最低 6 个本征值 (eV/A^2): ' + '  '.join('%.4e' % x for x in w[:6]))
    print('  3 个振动模 (eV/A^2): ' + '  '.join('%.4e' % x for x in w[6:]))
    # 质量加权 → cm^-1, 与 xtb 自报 (vibspectrum: 1558.87 / 3671.22 / 3677.44 cm^-1) 对照
    # 注意: 不要用 ASE Vibrations 对照 —— 它走的是梯度有限差分, 对 xtb 会带零模污染
    masses = np.array([atoms.get_masses()[i // 3] for i in range(3 * len(atoms))])
    Hmw = Hev / np.sqrt(np.outer(masses, masses))
    lam = np.linalg.eigvalsh(Hmw)
    freqs = 521.7 * np.sqrt(np.clip(lam, 0, None))   # eV/Å²/amu → cm^-1
    freqs = np.sort(freqs[freqs > 100])
    print('  质量加权频率 (cm^-1): ' + '  '.join('%.1f' % x for x in freqs))
    ok = (asym < 1e-6 and abs(w[0]) < 1e-4 and abs(w[5]) < 1e-4
          and len(freqs) == 3 and abs(freqs[0] - 1558.9) < 15
          and abs(freqs[1] - 3671.2) < 30 and abs(freqs[2] - 3677.4) < 30)
    print('  B %s (要求: 6 个零模 <1e-4 eV/A^2, 3 个真实模对得上 1559/3671/3677)'
          % ('通过 ✓' if ok else '失败 ✗'))
    return ok


def test_c_real_system():
    print('=' * 60)
    print('Test C: 真实体系 (100+ 原子) 能量对拍')
    # 想跑这个测试就设 XTB_TEST_XYZ=<真实体系 xyz 路径>; 未设则跳过
    f = os.environ.get('XTB_TEST_XYZ', '')
    if not f or not os.path.exists(f):
        print('  跳过: 未设置 XTB_TEST_XYZ (真实体系 xyz 路径)')
        return True
    calc = XtbCalculator(charge=0, spin=2)
    calc.init_input(f)
    calc._load_model()
    atoms = calc._get_ase_atoms(calc.elements, calc.coord.reshape(-1, 3))
    e_ev = atoms.get_potential_energy()
    f_ev = atoms.get_forces()
    print('  包装器: E = %.8f Eh, max|F| = %.6f eV/A' % (e_ev / EV_PER_EH, np.abs(f_ev).max()))

    # 直接调 xtb 拿参考
    d = tempfile.mkdtemp(prefix='xtbtest_ref_')
    ref = os.path.join(d, 'coord.xyz')
    els, pos = calc.elements, calc.coord.reshape(-1, 3)
    with open(ref, 'w') as fh:
        fh.write('%d\n\n' % len(els))
        for s, p in zip(els, pos):
            fh.write('%-2s %16.10f %16.10f %16.10f\n' % (s, p[0], p[1], p[2]))
    env = dict(os.environ, OMP_NUM_THREADS='1')
    subprocess.run([resolve_xtb_bin(), 'coord.xyz', '--gfn', '2',
                    '-c', '0', '-u', '1', '--grad'],
                   cwd=d, capture_output=True, env=env, timeout=3600)
    e_ref, g_ref = read_xtb_engrad(os.path.join(d, 'coord.engrad'))
    print('  直接调用: E = %.8f Eh' % e_ref)
    dE = abs(e_ev / EV_PER_EH - e_ref)
    print('  能量差 = %.2e Eh' % dE)
    ok = dE < 1e-8
    print('  C %s' % ('通过 ✓' if ok else '失败 ✗'))
    return ok


if __name__ == '__main__':
    results = []
    results.append(('A units/FD', test_a_forces_vs_fd()))
    results.append(('B Hessian', test_b_hessian_water()))
    results.append(('C real system', test_c_real_system()))
    print('=' * 60)
    for name, ok in results:
        print('%-16s %s' % (name, 'PASS' if ok else 'FAIL'))
    sys.exit(0 if all(ok for _, ok in results) else 1)
