#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 UMA 数值 Hessian 转成 ORCA 的 .hess 文件, 供 %geom InHess Read 当初猜。

单位换算(这是关键, 容易错):
  MlpCalculator.numerical_hessian 声称返回 Hartree/Bohr^2, 但换算少乘了
  eV→Hartree 因子, 实际返回值 = 真实 Hartree/Bohr^2 × 27.211386。
  所以直接除以 27.211386 就得到正确的 Hartree/Bohr^2。

  (交叉验证: 用 C-H 伸缩力常数 ~500 N/m 检查过 —— code 单位 8.735 对应
   0.321 Hartree/Bohr^2, 8.735/27.2114 = 0.321 ✓)

用法: python3 mlp_hess_to_orca.py <combo> <输出名(不带.hess)>
     读 <体系目录>/sella_hess_mlp.txt 与目录里的 ts_*_sella_*.xyz
     写 <输出名>.hess

环境变量: TS_BASE (体系目录的父目录, 默认: 当前目录)
"""
import glob
import os
import sys

import numpy as np

BASE = os.environ.get("TS_BASE", os.getcwd())
HARTREE2EV = 27.211386245988
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
        "P": 30.974, "S": 32.06, "Cl": 35.45, "Br": 79.904, "I": 126.904,
        "Co": 58.933, "B": 10.81, "Si": 28.085}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    combo, outname = sys.argv[1], sys.argv[2]
    d = combo if os.path.isdir(combo) else os.path.join(BASE, combo)
    if not os.path.isdir(d):
        raise SystemExit(f"目录不存在: {d}  (TS_BASE={BASE})")
    H = np.loadtxt(os.path.join(d, "sella_hess_mlp.txt"))
    xyz_cands = sorted(glob.glob(os.path.join(d, "ts_*_sella_*.xyz")))
    if not xyz_cands:
        raise SystemExit(f"在 {d} 找不到 ts_*_sella_*.xyz")
    L = open(xyz_cands[0]).read().splitlines()
    n = int(L[0])
    atoms = [l.split() for l in L[2:2 + n]]
    assert H.shape == (3 * n, 3 * n), f"Hessian {H.shape} 与 {n} 原子不符"

    H = H / HARTREE2EV                      # -> Hartree/Bohr^2
    H = 0.5 * (H + H.T)                     # 对称化(ORCA 会假设对称)

    p = outname if outname.endswith(".hess") else outname + ".hess"
    with open(p, "w") as f:
        f.write("\n$orca_hessian_file\n\n")
        for sec, val in (("$act_atom", "  0"), ("$act_coord", "  0"),
                         ("$act_energy", "        0.000000"), ("$multiplicity", "  1")):
            f.write(f"{sec}\n{val}\n\n")
        # ORCA 的 .hess 按**每 5 列一块**写: 每块先打列号头, 再把所有行在这 5 列
        # 上的值列出。写成"一行一整行矩阵"(330 个数 ~6600 字符)会超 ORCA 的
        # 读缓冲 —— 先前的段错误就是这么来的。
        f.write("$hessian\n%d\n" % (3 * n))
        for blk in range(0, 3 * n, 5):
            cols = list(range(blk, min(blk + 5, 3 * n)))
            f.write("".join("%19d" % c for c in cols) + "\n")
            for i in range(3 * n):
                f.write("%5d" % i + "".join("%20.10E" % H[i][c] for c in cols) + "\n")
        f.write("\n$atoms\n%d\n" % n)
        for a in atoms:
            m = MASS.get(a[0])
            if m is None:
                raise SystemExit(f"未知元素 {a[0]}, 请补充质量")
            f.write("%-2s %13.5f %19.12f %19.12f %19.12f\n"
                    % (a[0], m, float(a[1]), float(a[2]), float(a[3])))
        f.write("\n$actual_temperature\n  0.000000\n")
        f.write("\n$frequency_scale_factor\n  1.000000\n")
        f.write("\n$end\n")
    print(f"已写 {p}  ({n} 原子, Hessian {H.shape})")
    w = np.linalg.eigvalsh(H)
    print(f"  本征值最低 5 个 (Hartree/Bohr^2): " +
          "  ".join(f"{x:.4e}" for x in w[:5]))
    print(f"  (负本征值个数 @<0: {int((w < 0).sum())};  换算成 eV/A^2 应与此前一致)")


if __name__ == "__main__":
    main()
