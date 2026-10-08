#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在指定几何上算 UMA 数值 Hessian, 并存成 numpy 文本(供转 ORCA .hess 用)。

为什么需要单独算: 目录里的 `*.hess_mlp` 是 iEIP **猜测点**处的 Hessian,
而 Sella 精修会把结构移动(有的移动 1-2 Å), 两者不是同一个几何。要把 Hessian
喂给 ORCA 当初猜, 必须在**做 OptTS 的那个起始几何**上取。

用法: python3 calc_mlp_hess.py <体系目录名或路径> [xyz文件名]
      默认找目录里的 ts_*_sella_*.xyz (即 Sella 精修结果)
产出: <体系目录>/sella_hess_mlp.txt

环境变量:
  TS_BASE    体系目录的父目录 (默认: 当前目录)
  UMA_MODEL  UMA 模型路径 (默认: <repo>/MLP/UMA/uma-s-1p1.pt)
  I_EIP_PATH iEIP 代码目录 (默认: <repo>/iEIP)
"""
import glob
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("I_EIP_PATH",
                                  os.path.join(_HERE, "..", "iEIP")))
from MlpCalculator import Gaussian09, numerical_hessian  # noqa: E402

BASE = os.environ.get("TS_BASE", os.getcwd())
MODEL = os.environ.get("UMA_MODEL",
                       os.path.join(_HERE, "..", "MLP", "UMA", "uma-s-1p1.pt"))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    combo = sys.argv[1]
    if os.path.isdir(combo):
        d = os.path.abspath(combo)
    else:
        d = os.path.join(BASE, combo)
    if not os.path.isdir(d):
        raise SystemExit(f"目录不存在: {d}  (TS_BASE={BASE})")
    combo = os.path.basename(d.rstrip("/"))

    if len(sys.argv) > 2:
        xyz_p = os.path.join(d, sys.argv[2])
    else:
        cands = sorted(glob.glob(os.path.join(d, "ts_*_sella_*.xyz")))
        if not cands:
            raise SystemExit(f"在 {d} 找不到 ts_*_sella_*.xyz, 请显式给 xyz 文件名")
        xyz_p = cands[0]

    L = open(xyz_p).read().splitlines()
    n = int(L[0])
    els = [l.split()[0] for l in L[2:2 + n]]
    xyz = np.array([[float(x) for x in l.split()[1:4]] for l in L[2:2 + n]])
    print(f"{combo}: {n} 原子, 几何 {xyz_p}")

    calc = Gaussian09(model="uma", model_path=MODEL, device="cpu",
                      charge=0, spin=2)
    a = calc._get_ase_atoms(els, xyz)
    e = float(a.get_potential_energy())
    print(f"E = {e:.6f} eV")
    t0 = time.time()
    H = numerical_hessian(a, calc._calculator, delta=0.005)
    print(f"Hessian 算完, 用时 {(time.time()-t0)/60:.1f} min, shape={H.shape}")
    out = os.path.join(d, "sella_hess_mlp.txt")
    np.savetxt(out, H)
    print("已写", out)


if __name__ == "__main__":
    main()
