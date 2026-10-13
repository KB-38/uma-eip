#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""直接用 MLP（UMA / MACE / xtb）把一个结构优化到**极小点**。

不进 ORCA/Gaussian/iEIP —— 模型在进程内算力，一步秒级。
- 过渡态：用 iEIP（iEIP/iEIP.py 或 iEIP_mlp.py）或 Sella（sella_refine.py），
  或用 ORCA 的 OptTS 跑 UMA 面（orca-uma/scripts/run_ts.sh）
- 要频率验证：scripts/mlp_freq.py

用法:
    python3 mlp_opt.py structure.xyz [选项]

选项:
    --engine uma|mace|xtb   后端 (默认 uma; mace 需 --model-path)
    --charge N --spin M     覆盖电荷/多重度 (默认读 xyz 第二行的 charge=/spin=)
    --fmax 0.02             收敛判据 eV/Å (默认 0.02)
    --steps 500             最大步数
    --model-path PATH       模型文件 (UMA 默认用 <repo>/MLP/UMA/uma-s-1p1.pt)
    --device cpu|cuda
    --out FILE              输出结构 (默认 <名字>_opt.xyz)

产物: <名字>_opt.xyz (优化后结构), opt.traj (轨迹), opt.log (能量/力收敛过程)
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'iEIP'))


def fmax_ase(forces):
    """ASE 判据的 fmax = 单原子力矢量的模的最大值 (优化器收敛就是用这个)。
    注意与 iEIP/Sella 用的 "分量绝对值最大" 不是同一个量, 两者差别可达 ~15%。"""
    return float(np.sqrt((np.asarray(forces) ** 2).sum(axis=1).max()))


FMAX_NOTE = '(ASE 判据: 单原子力模)'


def build_calculator(args):
    if args.engine == 'xtb':
        from XtbCalculator import XtbCalculator
        return XtbCalculator(charge=args.charge, spin=args.spin)
    from MlpCalculator import Gaussian09
    return Gaussian09(model=args.engine, model_path=args.model_path,
                      device=args.device, charge=args.charge, spin=args.spin)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('xyz')
    ap.add_argument('--engine', default='uma', choices=['uma', 'mace', 'xtb'])
    ap.add_argument('--charge', type=int, default=None)
    ap.add_argument('--spin', type=int, default=None)
    ap.add_argument('--fmax', type=float, default=0.02)
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--model-path', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    from MlpCalculator import parse_xyz
    els, coords, q_file, s_file = parse_xyz(args.xyz)
    args.charge = q_file if args.charge is None else args.charge
    args.spin = s_file if args.spin is None else args.spin

    tag = os.path.basename(args.xyz).rsplit('.', 1)[0]
    out = args.out or ('%s_opt.xyz' % tag)

    print('==============================================')
    print('  MLP 优化 (极小点)')
    print('  结构: %s  (%d 原子)' % (args.xyz, len(els)))
    print('  后端: %s   电荷=%d 多重度=%d' % (args.engine, args.charge, args.spin))
    print('  判据: fmax < %.4f eV/Å, 最多 %d 步' % (args.fmax, args.steps))
    print('==============================================')

    t0 = time.time()
    calc = build_calculator(args)
    atoms = calc._get_ase_atoms(els, np.asarray(coords))
    e0 = atoms.get_potential_energy()
    f0 = np.asarray(atoms.get_forces())
    print('起点: E = %.6f eV, fmax = %.4f eV/Å %s'
          % (e0, fmax_ase(f0), FMAX_NOTE))

    from ase.optimize import LBFGS

    class _Tee:
        """同时写到 stdout 和 opt.log —— SLURM 日志里能实时看进度。"""
        def __init__(self, *streams):
            self.streams = streams

        def write(self, s):
            for st in self.streams:
                st.write(s)

        def flush(self):
            for st in self.streams:
                st.flush()

    logf = open('opt.log', 'w')
    opt = LBFGS(atoms, logfile=_Tee(sys.stdout, logf),
                trajectory='opt.traj', alpha=50)
    opt.run(fmax=args.fmax, steps=args.steps)
    logf.close()

    e1 = atoms.get_potential_energy()
    f1 = np.asarray(atoms.get_forces())
    conv = fmax_ase(f1) < args.fmax          # 与 ASE 优化器同一个判据
    print('----------------------------------------------')
    print('用时 %.1f min, %d 步' % ((time.time() - t0) / 60, opt.nsteps))
    print('终点: E = %.6f eV (ΔE = %+.1f meV), fmax = %.4f eV/Å %s  [%s]'
          % (e1, 1000 * (e1 - e0), fmax_ase(f1), FMAX_NOTE,
             '已收敛' if conv else '未收敛 (=还要给更多 --steps)'))

    from ase.io import write
    atoms.info.pop('charge', None)
    write(out, atoms)
    with open(out) as f:
        body = f.readlines()[2:]
    with open(out, 'w') as f:
        f.write('%d\n' % len(atoms))
        f.write('%s opt (MLP %s) E=%.6f eV fmax=%.4f charge=%d spin=%d\n'
                % (tag, args.engine, e1, fmax_ase(f1), args.charge, args.spin))
        f.writelines(body)
    print('已写: %s (轨迹 opt.traj, 过程 opt.log)' % out)


if __name__ == '__main__':
    main()
