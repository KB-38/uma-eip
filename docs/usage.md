# 使用手册

> 返回 [项目首页](../README.md) · 另见 [实测数据与已知边界](results.md)、[许可与第三方组件](../THIRD_PARTY.md)。

本手册覆盖环境准备、引擎选择、三条运行路线、输入输出与排障。命令默认在**仓库根目录**执行，`<repo>` 指仓库根目录；所有脚本都支持 `--help`。

## 1. 准备环境

### 1.1 Python 环境（二选一）

```bash
# 路线 A（推荐）：解压原机器的 conda-pack，免 conda，解压即用
mkdir -p envs/mlp_eip_pack
tar -xzf /path/to/mlp_eip_conda_pack.tar.gz -C envs/mlp_eip_pack
export MLP_ENV="$PWD/envs/mlp_eip_pack"

# 路线 B：从 yml 重建（需要 conda，约 10–20 分钟）
bash env/rebuild_env.sh mlp_eip
export MLP_ENV=$(conda run -n mlp_eip python -c 'import sys,os; print(os.path.dirname(os.path.dirname(sys.executable)))')
```

conda-pack 环境要求 **x86_64 Linux、glibc ≥ 2.34**（Rocky 9 实测）。检查环境：

```bash
envs/mlp_eip_pack/bin/python -c "import fairchem.core, torch, ase; print('ok')"
```

### 1.2 UMA 模型权重（gated）

UMA 权重不随本仓库分发（`uma-s-1p1.pt` 约 1.1 GB，且已在 `.gitignore` 中）。

1. 登录 [facebook/UMA](https://huggingface.co/facebook/UMA)，申请访问并接受 **FAIR Chemistry License v1**；
2. 登录 Hugging Face 后下载，将权重放到 `MLP/UMA/uma-s-1p1.pt`：

```bash
huggingface-cli login
huggingface-cli download facebook/UMA checkpoints/uma-s-1p1.pt --local-dir ./MLP/UMA
mv ./MLP/UMA/checkpoints/uma-s-1p1.pt ./MLP/UMA/uma-s-1p1.pt
```

论文中的致谢要求、再分发限制和镜像说明见 [MLP/UMA/README.md](../MLP/UMA/README.md) 与 [THIRD_PARTY.md](../THIRD_PARTY.md)。**不要把 `*.pt` 权重提交到仓库。**

### 1.3 可选引擎

- **ORCA** ≥ 5.0.4（推荐 6.x）：`export ORCA_BIN=/path/to/orca`
- **Gaussian** 09 / 16：`export GAUSS_BIN=/path/to/g16`（或 `g09`）
- **xTB**：`export XTB_BIN=/path/to/xtb`
- **MACE**：需要自备模型；`--engine mace`

## 2. 引擎一览与体检

| 引擎 | 驱动目录 | 输入 | 成本 | 用途 |
|------|----------|------|------|------|
| `uma` | `iEIP/` | `.xyz` | 秒–分钟 | **主力**：扫 TS 初猜 |
| `mace` | `iEIP/` | `.xyz` | 秒–分钟 | 备选 MLP（需自备模型） |
| `xtb` | `iEIP/` | `.xyz` | 亚秒 | 半经验 GFN2，超快粗筛 |
| `orca` | `iEIP/` 或 `iEIP-gauss/` | `.inp` | 小时 | DFT 面找 TS / DFT 验证 |
| `g09` | `iEIP-gauss/` | `.gjf` | 小时 | 同上（Gaussian 09） |
| `g16` | `iEIP-gauss/` | `.gjf` | 小时 | 同上（Gaussian 16） |

**换新机器第一件事**：跑冒烟测试确认该机上的引擎可用：

```bash
python3 scripts/test_engine.py --engine g16                   # 或 g09 / orca / uma / xtb
python3 scripts/test_engine.py --engine all --skip-missing    # 体检模式
```

它用内置的水分子把 `init_input → generate_input → run → get_energy → get_force → get_hess` 整条链路走一遍，逐步打印 PASS/FAIL 与耗时。

## 3. 三条路线速查

| 路线 | 核心 | 适用 |
|------|------|------|
| **A · MLP 快线** | iEIP → Sella → UMA Hessian → DFT OptTS | 主力：大体系 TS 初猜 |
| **B · QM 搜索** | iEIP 直接驱动 ORCA / Gaussian 的 DFT 面 | 小体系或需要 DFT 直接搜索 |
| **C · ORCA × UMA** | ORCA 的 Opt / OptTS / NEB-TS / NumFreq 跑 UMA 面 | 论文复现路线 |

### A. 直接用 MLP 算（UMA / MACE / xTB，不进任何 QM 程序）

| 目标 | 前台 | 投 SLURM |
|------|------|----------|
| 优化到极小点（中间体/端点） | `python3 scripts/mlp_opt.py mol.xyz` | `scripts/sub_mlp opt mol.xyz` |
| 数值频率（0 虚频=极小点，1=TS） | `python3 scripts/mlp_freq.py mol.xyz` | `scripts/sub_mlp freq mol.xyz` |

```bash
export MLP_ENV="$PWD/envs/mlp_eip_pack"   # 或重建后的 conda 环境
export HF_HUB_OFFLINE=1                    # 离线加载本地模型

python3 scripts/mlp_opt.py  mol.xyz --engine uma          # 也支持 mace / xtb
python3 scripts/mlp_freq.py mol_opt.xyz                   # 产物 mol_opt_freq.txt
python3 scripts/mlp_freq.py mol.xyz --opt                 # 先 BFGS 优化再算频率
./scripts/sub_mlp freq mol.xyz --charge 0 --spin 2        # 默认 4 核 / 8G / 48h
```

产物：`<名字>_opt.xyz`、`opt.traj`、`opt.log`；频率另有 `<名字>_freq.txt`、`<名字>.hess_mlp`（可直接喂 `scripts/mlp_hess_to_orca.py`）、每个虚频模的动画 `<名字>.mode-<n>.xyz`，并打印谐振 ZPE。中断后重跑自动续算（`<名字>.hess_partial.npz`，正常结束自动删除）。

### B. iEIP 找过渡态

| 目标 | 前台 | 投 SLURM |
|------|------|----------|
| UMA/xtb 找 TS（主力，快） | `iEIP/run_iEIP_mlp A.xyz B.xyz` | `./scripts/sub_uma_eip A.xyz B.xyz` |
| Sella 精修成一阶鞍点 | `python3 scripts/sella_refine.py <体系目录> --internal` | `./scripts/batch_sella.sh combos.txt 2 4` |
| QM（ORCA/G09/G16）的 DFT 面找 TS | `iEIP-gauss/run_iEIP A.gjf B.gjf --engine g16` | `./scripts/sub_eip --engine g16 A.gjf B.gjf` |

```bash
./scripts/sub_uma_eip --engine uma A.xyz B.xyz     # 默认 uma；也支持 xtb
./scripts/sub_eip --engine orca A.inp B.inp        # ORCA 版（.inp）
./scripts/sub_eip --engine g16  A.gjf B.gjf        # Gaussian 版（.gjf）
```

### C. ORCA 驱动 UMA（ORCA 的优化器 / NEB-TS / OptTS 跑 UMA 面）

先 `bash orca-uma/setup.sh` 装好 oet（详见 [orca-uma/README.md](../orca-uma/README.md)）。

| 目标 | 前台 | 投 SLURM（服务自启） |
|------|------|---------------------|
| 几何优化 | `orca-uma/scripts/run_opt.sh mol.xyz` | `orca-uma/scripts/sub_orca_uma.sh opt mol.xyz` |
| 过渡态精修（OptTS） | `orca-uma/scripts/run_ts.sh ts_guess.xyz` | `orca-uma/scripts/sub_orca_uma.sh ts ts_guess.xyz` |
| NEB-TS 找 TS | `orca-uma/scripts/run_nebts.sh A.xyz B.xyz` | `orca-uma/scripts/sub_orca_uma.sh nebts A.xyz B.xyz` |
| 数值频率 | `orca-uma/scripts/run_freq.sh mol.xyz` | `orca-uma/scripts/sub_orca_uma.sh freq mol.xyz` |
| 加 GFN2-xTB ALPB 溶剂化 | 任意命令加 `--solvent toluene` | 同左 |

```bash
# 前台跑：想让 UMA 只加载一次，要先起常驻服务（否则每次调用重载模型约 10 s）
bash orca-uma/scripts/start_server.sh -n 6
bash orca-uma/scripts/run_nebts.sh A.xyz B.xyz --name ts1 --solvent THF
# 投 SLURM：服务在作业内自启，不用手动
bash orca-uma/scripts/sub_orca_uma.sh nebts A.xyz B.xyz --name ts1 --images 8
```

## 4. 输入格式

两个 xyz，**原子顺序必须一致**（iEIP 按原子编号配对），第二行必须写 charge/spin：

```text
100
charge=0 spin=2
Co    0.000000   0.000000   0.000000
...
```

`scripts/inp2xyz.py` / `scripts/gjf2xyz.py` 可以从 ORCA `.inp` / Gaussian `.gjf` 直接转。

## 5. 各部分用法

### 5.1 iEIP-MLP 找 TS（UMA 后端）

```bash
./scripts/sub_uma_eip A.xyz B.xyz [--charge 0 --spin 2] [额外的 sbatch 参数]
```

产物（在 `A.xyz` 所在目录）：

| 文件 | 内容 |
|------|------|
| `ts_<tag>_guess.xyz` | iEIP 收敛的 TS 猜测（**用这个**） |
| `freq_H_1.xyz` / `.hess_mlp` | 猜测点的数值 Hessian（Sella 精修要用） |
| `ts_<tag>_sella_int.xyz` | Sella 精修后的一阶鞍点（跑过精修才有） |
| `iEIP_mlp_output.log` | 运行日志 |

`<tag>` = 输入文件名的第一段（如 `LME_COOH_H_2.xyz` → `LME`）。

### 5.2 Sella 精修（必做）

iEIP 收敛判据只看 Hessian 最低本征矢与搜索方向的**重叠度**，收敛点不是真驻点（残余力 0.24–0.58 eV/Å），而且旧版实现里 `run_TS_search()` 只做 LBFGS 最小化。本仓库的 `iEIP_mlp.py` 已把这一步换成 Sella 真鞍点搜索（`order=1, internal=True`）；对历史结果也可以事后补精修：

```bash
python3 scripts/sella_refine.py <体系目录> --internal   # 单体系，约 2–5 分钟
./scripts/batch_sella.sh combos.txt 2 4                   # 批量，2 并发 × 4 线程
```

实测数据与边界见 [results.md](results.md)。

### 5.3 DFT 验证闭环（ORCA）

MLP 只能给初猜，最终 TS 要 DFT 确认。推荐流程（已在 wB97X-D3/def2-SVP 下全流程验证）：

```bash
# 1. 在 Sella 精修后的几何上算 UMA 数值 Hessian（约 25 min）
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

1. **ORCA 的 `Geometry convergence` 表不可信**——与同循环 `CARTESIAN GRADIENT` 块算出的梯度值比值可达 0.39–3.99。达标判断必须直接读 `CARTESIAN GRADIENT` 块。
2. OptTS 跑到后期会陷入**极限环**（能量波动 0.1 meV）。不要等 ORCA 报收敛，跑一段后取梯度最好的几何，另做 `! EnGrad` 单点复核（RMS < 1e-4、MAX < 3e-4 Eh/bohr 算通过）。
3. ORCA **必须用完整路径调用**（否则 `ORCA has to be called with full pathname` 秒退）。

实测参考：UMA TS 初猜处 DFT 梯度 MAX 1.31e-2 Eh/bohr（离驻点远，100 倍超判据），但 OptTS 100 循环内降 70 倍到 1.86e-4 通过——**UMA 初猜离 DFT 鞍点确实很近**。

### 5.4 iEIP + QM 驱动（ORCA / G09 / G16 直接迭代找 TS）

慢（每次力/频率都是一次真 QM 作业），初猜差、MLP 不适用时才用。
**ORCA 版和 Gaussian 版是两份独立代码**（输入/中间文件格式不同），提交脚本按引擎选目录：

```bash
# ORCA 版（iEIP/，输入 .inp）
export ORCA_BIN=/path/to/orca            # ORCA ≥ 5.0.4（推荐 6.x）
./scripts/sub_eip --engine orca A.inp B.inp

# Gaussian 版（iEIP-gauss/，输入 .gjf）—— G09 与 G16 同一份代码
export GAUSS_BIN=/path/to/g16            # 或 --gauss-bin /path/to/g16
./scripts/sub_eip --engine g16 A.gjf B.gjf
./scripts/sub_eip --engine g09 A.gjf B.gjf
```

`.gjf` 路由行要求 `#p force nosymm ...`，`%nprocshared`/`%mem` 按机器改（详见 [iEIP-gauss/README.md](../iEIP-gauss/README.md)）。

**Gaussian 侧三个实测要点**（`iEIP-gauss/` 里已处理）：

1. **>50 原子体系必须加 `geom=printinputorient`** —— Gaussian 默认不为大体系打印 `Input orientation` 块，而代码靠它读几何；不加会在 TS 那一步解析失败。本仓库的 `generate_input*` 会自动补，`EIP_NO_PRINTORIENT=1` 可关。
2. **`formchk` 要用与主程序配套的那份**（G16 的 `.chk` 被 G09 的 formchk 读会版本错配），代码按“与主程序同目录”优先解析。
3. 论文原版用的 `np.mat` 已在 NumPy 2.0 移除 → 本副本已统一改为 `np.asmatrix`（与生产中的 ORCA 版一致）。

### 5.5 ORCA 驱动 UMA（路线 C）

用 ORCA 自己的 Opt / NEB-TS / NUMFREQ 跑 UMA 面（可选叠加 GFN2-xTB ALPB 溶剂化），见 [orca-uma/README.md](../orca-uma/README.md)：`bash orca-uma/setup.sh` 装好后 `bash orca-uma/scripts/run_nebts.sh A.xyz B.xyz --name ts1`。

### 5.6 xTB 后端（实验性）

`--model xtb` 走 GFN2 半经验（子进程调 `xtb` 二进制，无需 Python 绑定），接口与 UMA 完全一致，Hessian 走 `xtb --hess`（零模干净）：

```bash
export XTB_BIN=/path/to/xtb
./scripts/sub_uma_eip --engine xtb A.xyz B.xyz    # EIP_ENGINE=xtb / EIP_MODEL=xtb 也行
python3 iEIP/test_xtb_backend.py                  # 自检（水分子单位/频率对拍）
```

122 原子体系单点：冷启动 ~1.0 s，热启动 ~0.5 s。

xtb 路径的两个已知坑（代码里已按此实现，换环境时别改回去）：

1. **Hessian 必须走 `xtb --hess`**，不能用解析梯度做有限差分——xTB 文本梯度的平动/转动零模有 ~0.9 eV/Å² 系统污染（判虚频阈值的 90 倍），会把虚频数假报 +3~+6。
2. **Sella 精修在 xTB 面上会偶发 `LinAlgError: SVD did not converge`**（内坐标退化），崩溃后残留的 `ts_*_final.xyz` 可能停在半路或滑到极小点，**不能直接当 TS 用**。可对 `ts_*_guess.xyz` 重跑精修（自动重启 + 终验虚频）。

## 6. 环境变量一览

| 变量 | 默认 | 说明 |
|------|------|------|
| `UMA_MODEL` | `<repo>/MLP/UMA/uma-s-1p1.pt` | 模型路径 |
| `MLP_ENV` | `<repo>/envs/mlp_eip_pack` | Python 环境根目录 |
| `EIP_ENGINE` | `uma`（快驱动）/ `orca`（QM 驱动） | 后端：`uma`/`mace`/`xtb` 或 `orca`/`g09`/`g16` |
| `EIP_MODEL` | — | `EIP_ENGINE` 的历史别名（两个都认） |
| `XTB_BIN` | PATH 里找 | xtb 可执行文件 |
| `ORCA_BIN` | `/opt/orca/current/orca` | ORCA 可执行文件 |
| `GAUSS_BIN` | PATH 里找 `g09`/`g16` | Gaussian 主程序 |
| `GAUSS_FORMCHK` / `GAUSS_UNFCHK` | 与主程序同目录 | 可显式覆盖 |
| `SLURM_PARTITION` | `compute` | 分区 |
| `SLURM_CPUS` / `SLURM_MEM` / `SLURM_TIME` | `4` / `8G` / `24:00:00`（QM: 10 核 / 20–26G） | 资源 |
| `TS_BASE` | 当前目录 | 体系目录的父目录（Sella/分析脚本用） |
| `I_EIP_PATH` | `<repo>/iEIP`（或 `iEIP-gauss`） | iEIP 代码目录 |

## 7. 大文件获取

| 文件 | 大小 | 获取方式 |
|------|------|----------|
| `MLP/UMA/uma-s-1p1.pt` | 1.1G | 见 [MLP/UMA/README.md](../MLP/UMA/README.md)（HF 申请并接受 FAIR Chemistry License v1 后下载；权重不入库） |
| `envs/mlp_eip_pack/` | 4.3G | 旧机器上的 `mlp_eip_conda_pack.tar.gz` 解压；或用 `env/rebuild_env.sh` 重建 |
| ORCA | — | 目标机自带 ORCA ≥ 5.0.4 即可，无需安装包 |

## 8. 仓库结构

```text
uma-eip/
├── iEIP/                    ← ORCA 版驱动 + 快驱动（UMA/xtb）
│   ├── iEIP_mlp.py          ← 【快驱动】MLP 版主程序（UMA / mace / xtb 后端）
│   ├── MlpCalculator.py     ← UMA/MACE 计算器（Gaussian09 兼容接口，进程内，免 QM 程序）
│   ├── XtbCalculator.py     ← xtb (GFN2) 半经验后端（子进程调用）
│   ├── iEIP.py + Orca.py    ← 【ORCA 版驱动】主程序 + ORCA 接口（.inp / .engrad / .gbw）
│   ├── Gaussian09.py / IDPP.py / Bofill.py / Spline.py / ...  ← 原版辅助模块
│   ├── run_iEIP_mlp / run_iEIP  ← 免 SLURM 直接运行的启动脚本
│   └── test_xtb_backend.py  ← xtb 后端自检（水分子 + 真实体系）
├── iEIP-gauss/              ← 【Gaussian 版驱动】论文原版（.gjf / .log / .fchk）
│   ├── iEIP.py + Gaussian09.py  ← G09/G16 同一份代码，--engine / GAUSS_BIN 切换
│   ├── run_iEIP             ← 启动器（--engine g09|g16）
│   └── example/ readme/     ← 论文自带示例与文档
├── orca-uma/                ← ORCA 驱动 UMA（论文复现路线，需 ORCA 6）
│   ├── setup.sh             ← 装 oet 上游 + 打本地补丁
│   ├── patches/ config/ bin/ scripts/ src/  ← 优化/NEB-TS/频率 工作流
│   └── README.md
├── scripts/
│   ├── mlp_opt.py           ← ★ 直接用 MLP 优化到极小点（UMA/mace/xtb）
│   ├── mlp_freq.py          ← ★ 直接用 MLP 算数值频率（虚频数判驻点）
│   ├── sub_mlp              ← SLURM 提交：上面两个（sub_mlp opt|freq x.xyz）
│   ├── sub_uma_eip          ← SLURM 提交：iEIP 找 TS（--engine uma|mace|xtb）
│   ├── sub_eip              ← SLURM 提交：iEIP+QM 找 TS（--engine orca|g09|g16）
│   ├── test_engine.py       ← ★ 任意引擎冒烟测试（换新机器先跑这个）
│   ├── sella_refine.py      ← 单体系：Sella 把 TS 猜测精修成一阶鞍点
│   ├── batch_sella.sh       ← 批量 Sella 精修（可续跑）
│   ├── calc_mlp_hess.py     ← 在指定几何上算 UMA 数值 Hessian
│   ├── mlp_hess_to_orca.py  ← UMA Hessian → ORCA .hess（喂 OptTS 初猜）
│   ├── inp2xyz.py / gjf2xyz.py            ← ORCA .inp / Gaussian .gjf → xyz
│   └── compare_ts.py / generate_viz.py    ← TS 对比与可视化（项目示例）
├── env/
│   ├── mlp_eip_env.yml / mlp_eip_pip_freeze.txt  ← 环境描述（重建用）
│   ├── e3nn_mixin_patched.py                     ← torch 2.8+ 序列化补丁
│   └── rebuild_env.sh                            ← 从 yml 重建环境
├── MLP/UMA/                 ← 放 uma-s-1p1.pt（模型不入库，见该目录 README）
├── examples/                ← 示例反应物/产物 xyz（100 原子 Co 配合物）
├── docs/                    ← 使用手册、实测数据与本页图片
└── THIRD_PARTY.md           ← 第三方组件与许可
```

**不入库的大文件**：`MLP/UMA/uma-s-1p1.pt`（1.1G）、`envs/mlp_eip_pack/`（4.3G conda-pack 环境）、ORCA 安装包（584M，目标机一般不用）。

## 9. 继续阅读

- [实测数据与已知边界](results.md)：Sella 收敛率、DFT 对拍、失败模式与适用域
- [许可与第三方组件](../THIRD_PARTY.md)：UMA、fairchem、LME、ORCA/Gaussian 等
- [MLP/UMA/README.md](../MLP/UMA/README.md)：UMA 权重获取、许可与校验
- [orca-uma/README.md](../orca-uma/README.md)：ORCA 驱动 UMA 的完整说明
