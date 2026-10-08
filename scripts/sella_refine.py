#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 Sella 把 iEIP 的 TS 猜测真正精修成一阶鞍点。

背景: `iEIP_mlp.py` 的 `run_TS_search()` 原本该做这件事, 但实现是纯 LBFGS
最小化(见该函数注释与 ts_opt_*.log 的单调下降能量), 所以 ts_*_final.xyz
是"没收敛完的极小点", 其虚频计数没有物理意义。

本脚本拿已存在的 `ts_LME_guess.xyz`(= iEIP 收敛点, 也是 freq_H_1.xyz)作为起点:
  1. 读 `freq_H_1.hess_mlp` 作为初猜 Hessian
  2. 用 Sella(order=1) 做真正的一阶鞍点搜索
  3. 在精修后的结构上重算数值 Hessian, 数虚频

单位说明: `MlpCalculator.numerical_hessian` 的换算少乘了 eV→Hartree 因子,
返回值 = 真实 Hartree/Bohr² × 27.2114。本脚本统一换算成 ASE/Sella 约定的
eV/Å²:  H[eV/Å²] = H[code] / Bohr2Angs²。数虚频只看符号, 不受标量因子影响。

用法: python3 sella_refine.py <体系目录名或路径> [fmax, 默认0.02] [steps, 默认300]
        [--internal] [--charge N] [--spin M]

目录下需有 iEIP-MLP 跑出来的 `ts_*_guess.xyz` 与对应的 `*.hess_mlp`
(都会自动按 glob 找, 找不到可用环境变量覆盖)。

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

BOHR2ANGS = 0.529177249
MODEL = os.environ.get("UMA_MODEL",
                       os.path.join(_HERE, "..", "MLP", "UMA", "uma-s-1p1.pt"))
BASE = os.environ.get("TS_BASE", os.getcwd())


def read_xyz(path):
    L = open(path).read().splitlines()
    n = int(L[0])
    els = [l.split()[0] for l in L[2:2 + n]]
    xyz = np.array([[float(x) for x in l.split()[1:4]] for l in L[2:2 + n]])
    return els, xyz


def write_xyz(path, els, xyz, comment):
    with open(path, "w") as f:
        f.write(f"{len(els)}\n{comment}\n")
        for e, c in zip(els, xyz):
            f.write(f"{e:2s} {c[0]:16.8f} {c[1]:16.8f} {c[2]:16.8f}\n")


def count_imag(els, xyz, calc, delta=0.005):
    """数值 Hessian → (虚频数@各阈值, 最低 8 个本征值)"""
    atoms = calc._get_ase_atoms(els, xyz)
    H = numerical_hessian(atoms, calc._calculator, delta=delta)
    w = np.linalg.eigvalsh(0.5 * (H + H.T))
    # code 单位 → eV/Å²
    w_ev = w / BOHR2ANGS ** 2
    counts = {t: int((w_ev < -t).sum()) for t in (1e-2, 1e-1, 1.0)}
    return counts, w_ev[:8]


def main():
    argv = sys.argv[1:]
    flags = {a for a in argv if a.startswith("--")}
    pos, charge, spin = [], 0, 2
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--charge", "--spin"):
            if i + 1 >= len(argv):
                raise SystemExit(f"{a} 后面缺一个值")
            if a == "--charge":
                charge = int(argv[i + 1])
            else:
                spin = int(argv[i + 1])
            i += 2
            continue
        if not a.startswith("--"):
            pos.append(a)
        i += 1
    if not pos:
        raise SystemExit(__doc__)
    combo = pos[0]
    fmax = float(pos[1]) if len(pos) > 1 else 0.02
    steps = int(pos[2]) if len(pos) > 2 else 300
    internal = "--internal" in flags
    diag_every = int(os.environ.get("SELLA_DIAG_EVERY", "3"))
    tag = "int" if internal else "cart"

    # 体系目录: 直接给路径, 或者给 <TS_BASE>/ 下的目录名
    if os.path.isdir(combo):
        d = os.path.abspath(combo)
    else:
        d = os.path.join(BASE, combo)
    if not os.path.isdir(d):
        raise SystemExit(f"目录不存在: {d}  (TS_BASE={BASE})")
    combo = os.path.basename(d.rstrip("/"))

    # 自动找 iEIP-MLP 的产物
    guess_files = sorted(glob.glob(os.path.join(d, "ts_*_guess.xyz")))
    hess_files = sorted(glob.glob(os.path.join(d, "*.hess_mlp")))
    if not guess_files:
        raise SystemExit(f"在 {d} 找不到 ts_*_guess.xyz (iEIP-MLP 的 TS 猜测)")
    if not hess_files:
        raise SystemExit(f"在 {d} 找不到 *.hess_mlp (iEIP-MLP 的初猜 Hessian)")
    guess_path, hess_path = guess_files[0], hess_files[0]

    els, xyz0 = read_xyz(guess_path)
    H_code = np.loadtxt(hess_path)
    H_ev = H_code / BOHR2ANGS ** 2              # eV/Å², ASE 约定
    w0, V0 = np.linalg.eigh(0.5 * (H_code + H_code.T))
    v0 = np.real(V0[:, 0])                       # 最低本征矢(反应模式方向)

    print(f"=== {combo} ===")
    print(f"起点: {os.path.basename(guess_path)} ({len(els)} 原子), "
          f"charge={charge} spin={spin}")
    print("起点最低 8 个本征值 (eV/Å²): " +
          "  ".join(f"{x:.3e}" for x in (w0 / BOHR2ANGS ** 2)[:8]))

    calc = Gaussian09(model="uma", model_path=MODEL, device="cpu",
                      charge=charge, spin=spin)
    a0 = calc._get_ase_atoms(els, xyz0)
    e0 = a0.get_potential_energy()
    f0 = np.array(a0.get_forces())
    print(f"起点: E = {e0:.6f} eV, fmax = {np.abs(f0).max():.4f} eV/Å")

    # ---- Sella 一阶鞍点搜索 ----
    from sella import Sella
    atoms = calc._get_ase_atoms(els, xyz0)
    log = os.path.join(d, f"ts_sella_{tag}.log")
    traj = os.path.join(d, f"ts_sella_{tag}.traj")
    print(f"\nSella 模式: {'内坐标' if internal else '笛卡尔'}, "
          f"diag_every_n={diag_every}, fmax={fmax}, max steps={steps}")
    opt = Sella(atoms, order=1, logfile=log, trajectory=traj,
                v0=None if internal else v0, internal=internal,
                diag_every_n=diag_every)
    if not internal:
        opt.pes.H.set_B(H_ev)      # 注入初猜 Hessian(仅笛卡尔模式)
    t0 = time.time()
    err = None
    try:
        opt.run(fmax=fmax, steps=steps)
    except Exception as ex:
        err = f"{type(ex).__name__}: {ex}"
        print(f"[Sella 中断] {err}")
    dt = time.time() - t0

    xyz1 = atoms.get_positions()
    e1 = atoms.get_potential_energy()
    f1 = np.array(atoms.get_forces())
    conv = (np.abs(f1).max() < fmax)
    print(f"\nSella 用时 {dt/60:.1f} min, E = {e1:.6f} eV "
          f"(ΔE = {1000*(e1-e0):+.1f} meV)")
    print(f"最终 fmax = {np.abs(f1).max():.5f} eV/Å  "
          f"({'已收敛' if conv else '未收敛'})" + (f"  [{err}]" if err else ""))

    out = os.path.join(d, f"ts_{combo}_sella_{tag}.xyz")
    write_xyz(out, els, xyz1, f"Sella({tag}) refined from iEIP guess, "
              f"E={e1:.6f} eV, fmax={np.abs(f1).max():.5f}")
    print(f"已保存: {out}")

    # ---- 精修后结构的虚频 ----
    print("\n重算数值 Hessian (约 5-10 min)...")
    cnt, low = count_imag(els, xyz1, calc)
    print("最低 8 个本征值 (eV/Å²): " + "  ".join(f"{x:.3e}" for x in low))
    print(f"虚频数: < -0.01: {cnt[1e-2]}   < -0.1: {cnt[1e-1]}   < -1.0: {cnt[1.0]}")
    print(f"(真实反应模式应约 -1.8 eV/Å²; 噪声水平约 1e-5)")

    # 机器可读汇总行(供 batch 汇总脚本 grep)
    print(f"RESULT\t{combo}\t{tag}\t{e0:.6f}\t{e1:.6f}\t"
          f"{np.abs(f1).max():.6f}\t{dt/60:.1f}\t"
          f"{cnt[1e-2]}\t{cnt[1e-1]}\t{cnt[1.0]}\t{low[0]:.4e}")


if __name__ == "__main__":
    main()
