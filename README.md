# uma-eip — 用 UMA 机器学习势 + iEIP 快速找过渡态

把 **iEIP**（Improved Elastic Image Pair，TS 初猜算法）接到 **UMA-S-1.1**
机器学习势（fairchem）上，用几千倍于 DFT 的速度扫过渡态初猜；再配一套
ORCA/Gaussian 接口和 SLURM 提交脚本，形成完整工作流：

```
反应物 A.xyz + 产物 B.xyz
        │
        ├─(1) iEIP-MLP + UMA ──→ TS 猜测 (ts_*_guess.xyz)      [分钟级]
        │        │
        │        ├─(2) Sella 精修 ──→ 真一阶鞍点 (ts_*_sella_int.xyz)
        │        │
        │        └─(3) ORCA !OptTS (%geom InHess Read) ──→ DFT 验证的 TS
        │
        └─ 或 iEIP-DFT 直接调 ORCA 迭代找 TS（慢, 初猜差时用）
```

## 仓库结构

```
uma-eip/
├── iEIP/                    ← iEIP 代码 (MLP / DFT 两个版本 + 转换器接口)
│   ├── iEIP_mlp.py          ← MLP 版主程序 (UMA / xtb 后端)
│   ├── MlpCalculator.py     ← UMA/MACE 计算器 (Gaussian09 兼容接口, 免 ORCA 文件)
│   ├── XtbCalculator.py     ← xtb (GFN2) 后端 (实验性, 子进程调用)
│   ├── iEIP.py + Orca.py    ← 原版 DFT 版主程序 + ORCA 接口
│   ├── Gaussian09.py / IDPP.py / Bofill.py / Spline.py / ...  ← 原版辅助模块
│   ├── run_iEIP_mlp / run_iEIP  ← 免 SLURM 直接运行的启动脚本
│   └── test_xtb_backend.py  ← xtb 后端自检 (水分子+真实体系)
├── scripts/
│   ├── sub_uma_eip          ← SLURM 提交: iEIP-MLP 找 TS (主力)
│   ├── sub_eip              ← SLURM 提交: iEIP-DFT/ORCA 找 TS
│   ├── sella_refine.py      ← 单体系: Sella 把 TS 猜测精修成一阶鞍点
│   ├── batch_sella.sh       ← 批量 Sella 精修 (可续跑)
│   ├── calc_mlp_hess.py     ← 在指定几何上算 UMA 数值 Hessian
│   ├── mlp_hess_to_orca.py  ← UMA Hessian → ORCA .hess (喂 OptTS 初猜)
│   ├── inp2xyz.py / gjf2xyz.py            ← ORCA .inp / Gaussian .gjf → xyz
│   └── compare_ts.py / generate_viz.py    ← TS 对比与可视化 (项目示例)
├── env/
│   ├── mlp_eip_env.yml / mlp_eip_pip_freeze.txt  ← 环境描述 (重建用)
│   ├── e3nn_mixin_patched.py                     ← torch 2.8+ 序列化补丁
│   └── rebuild_env.sh                            ← 从 yml 重建环境
├── MLP/UMA/                 ← 放 uma-s-1p1.pt (模型不入库, 见该目录 README)
└── examples/                ← 示例反应物/产物 xyz (100 原子 Co 配合物)
```

**不入库的大文件**（获取方式见下文「大文件获取」）：
`MLP/UMA/uma-s-1p1.pt`(1.1G)、`envs/mlp_eip_pack/`(4.3G conda-pack 环境)、
ORCA 安装包(584M, 目标机一般不用)。

## 快速开始

### 1. Python 环境（二选一）

```bash
# 路线 A (推荐): 用原机器的 conda-pack 包, 免 conda, 解压即用
mkdir -p envs/mlp_eip_pack
tar -xzf /path/to/mlp_eip_conda_pack.tar.gz -C envs/mlp_eip_pack

# 路线 B: 从 yml 重建 (需要 conda, 约 10-20 分钟)
bash env/rebuild_env.sh mlp_eip
export MLP_ENV=$(conda run -n mlp_eip python -c 'import sys,os; print(os.path.dirname(os.path.dirname(sys.executable)))')
```

冒烟测试：

```bash
envs/mlp_eip_pack/bin/python -c "import fairchem.core, torch, ase; print('ok')"
```

### 2. UMA 模型

把 `uma-s-1p1.pt` 放到 `MLP/UMA/`（下载方式见 [MLP/UMA/README.md](MLP/UMA/README.md)）。

### 3. 找 TS

```bash
cd scripts
./sub_uma_eip ../examples/example_reactant.xyz ../examples/example_product.xyz
# → 作业提交到 SLURM, 在工作目录留下 ts_*_guess.xyz / freq_*.hess_mlp
```

免 SLURM 直接跑：

```bash
cd 工作目录
/path/to/uma-eip/iEIP/run_iEIP_mlp A.xyz B.xyz
```

## 输入格式

两个 xyz，**原子顺序必须一致**（iEIP 按原子编号配对），第二行必须写 charge/spin：

```
100
charge=0 spin=2
Co    0.000000   0.000000   0.000000
...
```

`inp2xyz.py` / `gjf2xyz.py` 可以从 ORCA `.inp` / Gaussian `.gjf` 直接转。

## 各部分用法

### iEIP-MLP 找 TS（UMA 后端）

```bash
./sub_uma_eip A.xyz B.xyz [--charge 0 --spin 2] [额外的 sbatch 参数]
```

产物（在 A.xyz 所在目录）：

| 文件 | 内容 |
|------|------|
| `ts_<tag>_guess.xyz` | iEIP 收敛的 TS 猜测（**用这个**） |
| `freq_H_1.xyz` / `.hess_mlp` | 猜测点的数值 Hessian（Sella 精修要用） |
| `ts_<tag>_sella_int.xyz` | Sella 精修后的一阶鞍点（跑过精修才有） |
| `iEIP_mlp_output.log` | 运行日志 |

`<tag>` = 输入文件名的第一段（如 `LME_COOH_H_2.xyz` → `LME`）。

### Sella 精修（必做）

iEIP 收敛判据只看 Hessian 最低本征矢与搜索方向的**重叠度**，收敛点不是真驻点
（残余力 0.24-0.58 eV/Å），而且在旧版实现里 `run_TS_search()` 只做 LBFGS 最小化。
本仓库的 `iEIP_mlp.py` 已把这一步换成 Sella 真鞍点搜索（`order=1, internal=True`），
对历史结果也可以事后补精修：

```bash
./sella_refine.py <体系目录> --internal          # 单体系, 约 2-5 分钟
./batch_sella.sh combos.txt 2 4                  # 批量, 2 并发 × 4 线程
```

实测：125 个"猜测点真实虚频≥2"的组合，**116/117 收敛为真一阶鞍点**；
精修本身约 2.7 min/个，主要时间花在数值 Hessian（100 原子 4 线程 ~20-25 min）。

### DFT 验证闭环（ORCA）

MLP 只能给初猜，最终 TS 要 DFT 确认。推荐流程（已在 wB97X-D3/def2-SVP 下全流程验证）：

```bash
# 1. 在 Sella 精修后的几何上算 UMA 数值 Hessian (~25 min)
python3 scripts/calc_mlp_hess.py <体系目录>

# 2. 转成 ORCA .hess（单位换算 + 分块格式都在脚本里处理好了）
python3 scripts/mlp_hess_to_orca.py <体系目录> TS_init
```

```orca
! OptTS wB97X-D3 def2-SVP RIJCOSX def2/J SMD(2-propanol) TightOpt
%geom
  InHess Read
  # 千万不要加 Recalc_Hess —— 每 10 步重算数值 Hessian 会让单循环从 12 分钟变成 1.8 小时
end
* xyzfile 0 2 TS_init.xyz
```

**判断 DFT 梯度的三个坑**：

1. **ORCA 的 `Geometry convergence` 表不可信**——与同循环 `CARTESIAN GRADIENT`
   块算出的梯度值比值可达 0.39-3.99。达标判断必须直接读 `CARTESIAN GRADIENT` 块。
2. OptTS 跑到后期会陷入**极限环**（能量波动 0.1 meV）。不要等 ORCA 报收敛，
   跑一段后取梯度最好的几何，另做 `! EnGrad` 单点复核（RMS<1e-4、MAX<3e-4 Eh/bohr 算通过）。
3. ORCA **必须用完整路径调用**（否则 "ORCA has to be called with full pathname" 秒退）。

实测参考：UMA TS 初猜处 DFT 梯度 MAX 1.31e-2 Eh/bohr（离驻点远，100 倍超判据），
但 OptTS 100 循环内降 70 倍到 1.86e-4 通过——**UMA 初猜离 DFT 鞍点确实很近**。

### iEIP-DFT（直接调 ORCA 迭代找 TS）

慢（每次力/频率都是一次 ORCA 作业），初猜差、MLP 不适用时才用：

```bash
export ORCA_BIN=/path/to/orca            # ORCA ≥ 5.0.4 (推荐 6.x)
./sub_eip A.inp B.inp
```

### xtb 后端（实验性）

`--model xtb` 走 GFN2 半经验（子进程调 `xtb` 二进制，无需 Python 绑定），
接口与 UMA 完全一致，Hessian 走 `xtb --hess`（零模干净）：

```bash
export XTB_BIN=/path/to/xtb
./scripts/sub_uma_eip A.xyz B.xyz          # 需 EIP_MODEL=xtb
EIP_MODEL=xtb ./scripts/sub_uma_eip A.xyz B.xyz
iEIP/test_xtb_backend.py                   # 自检 (水分子单位/频率对拍)
```

122 原子体系单点：冷启动 ~1.0 s，热启动 ~0.5 s。

xtb 路径的两个已知坑（代码里已按此实现，换环境时别改回去）：

1. **Hessian 必须走 `xtb --hess`**，不能用解析梯度做有限差分——xTB 文本梯度的
   平动/转动零模有 ~0.9 eV/Å² 系统污染（判虚频阈值的 90 倍），会把虚频数假报 +3~+6。
2. **Sella 精修在 xTB 面上会偶发 `LinAlgError: SVD did not converge`**（内坐标退化），
   崩溃后残留的 `ts_*_final.xyz` 可能停在半路或滑到极小点，**不能直接当 TS 用**。
   可对 `ts_*_guess.xyz` 重跑精修（自动重启 + 终验虚频）。

## 环境变量一览

| 变量 | 默认 | 说明 |
|------|------|------|
| `UMA_MODEL` | `<repo>/MLP/UMA/uma-s-1p1.pt` | 模型路径 |
| `MLP_ENV` | `<repo>/envs/mlp_eip_pack` | Python 环境根目录 |
| `EIP_MODEL` | `uma` | 后端: `uma` / `xtb` |
| `XTB_BIN` | PATH 里找 | xtb 可执行文件 |
| `ORCA_BIN` | `/opt/orca/current/orca` | ORCA 可执行文件 |
| `SLURM_PARTITION` | `compute` | 分区 |
| `SLURM_CPUS` / `SLURM_MEM` / `SLURM_TIME` | `4` / `8G` / `24:00:00` | 资源 |
| `TS_BASE` | 当前目录 | 体系目录的父目录 (Sella/分析脚本用) |
| `I_EIP_PATH` | `<repo>/iEIP` | iEIP 代码目录 |

## 大文件获取

| 文件 | 大小 | 获取方式 |
|------|------|----------|
| `MLP/UMA/uma-s-1p1.pt` | 1.1G | 见 [MLP/UMA/README.md](MLP/UMA/README.md) (旧机器 scp / HuggingFace `facebook/UMA`) |
| `envs/mlp_eip_pack/` | 4.3G | 旧机器上的 `mlp_eip_conda_pack.tar.gz` 解压；或用 `env/rebuild_env.sh` 重建 |
| ORCA | — | 目标机自带 ORCA ≥ 5.0.4 即可，无需安装包 |

conda-pack 环境要求：x86_64 Linux，glibc ≥ 2.34（Rocky 9 实测）。

## 已知局限（重要）

1. **UMA 给的是初猜，不是 TS**。MLP 鞍点处的 DFT 梯度超判据 ~100 倍，
   且主要**垂直于** MLP 反应模式（平行分量仅 7-24%）——势能面差异，换泛函/溶剂都修不了。
2. **能垒排序可信，绝对值不可信**。12 组合 DFT 对拍：Pearson r=+0.977、MAE 81 meV，
   但拟合 `y=0.658x+4 meV`——**MLP 系统性高估能垒约 1.5 倍**。筛选排序用它，报数必须 DFT。
3. **iEIP 有约 37% 组合不收敛**（625 组合钴催化体系实测：成功 384 / 未收敛 230 / 崩溃 11）。
   失败集中在位阻大的取代基（NMe2/tBu/acetyl 行列）。换体系先跑小样本估成功率。
4. **数值 Hessian 是主要成本**：100-120 原子 ~20-25 min（4 线程）。
5. 模型仅在 Co 配合物体系验证过；其他体系（特别是含其他金属）请自行对拍。
6. SLURM 若按提交时间 FIFO 排队，后提交的 Sella/DFT 作业会被先提交的大批作业挤掉，
   需要时用 `scontrol hold` / `release` 调度优先级。

## 致谢 / 来源

- iEIP 算法: *J. Chem. Theory Comput.* **2023**, 19 (8), 2410-2417
- UMA 模型与催化应用: Quirion et al., *ACS Catal.* **2026**, 16, 8053-8066
- Sella: *J. Chem. Theory Comput.* **2022**, 18 (5), 3027-3040
- 原版 iEIP 代码 (`iEIP.py`/`Orca.py`/`Gaussian09.py`/辅助模块) 来自上述工作，
  本仓库的 `iEIP_mlp.py`/`MlpCalculator.py`/`XtbCalculator.py`/`scripts/` 为适配 UMA 工作流的改动。
  本仓库为私有仓库，公开分发前请确认上游代码许可。
