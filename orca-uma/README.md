# orca-uma — ORCA 驱动 UMA（论文复现路线）

**ORCA 6 当驱动，UMA-S 当势能面**：ORCA 自己的优化器/NEB-TS/数值频率跑在 UMA 面上，
可选叠加 GFN2-xTB ALPB 溶剂化修正。复现 Quirion et al., *ACS Catal.* **2026**, 16, 8053-8066
的路线（本机验证：与论文 SP 能量 MAE < 0.001 kcal/mol）。

> 与仓库里 iEIP 两条路线的关系：
> - `../iEIP/`（UMA/xtb 直连）和 `../iEIP-gauss/`（Gaussian DFT）用 **iEIP 算法**找 TS；
> - 这里用 **ORCA 的 NEB-TS/OptTS** 找 TS。两条路互相竞争，按需选：
>   iEIP 快（分钟级初猜），ORCA NEB-TS 更贵但走的是标准 NEB-TS 流程。

## 架构

```
ORCA 6.1 (驱动: Opt / NEB-TS / NUMFREQ / GOAT)
   │  ExtOpt 接口 (ProgExt = oet_client / oet_uma)
   ▼
orca-external-tools (上游 GPL-3.0 项目)
   │  E + 梯度 (Eh, Eh/bohr)
   ▼
UMA-S-1.1 (fairchem MLIP, OMol25 task)
   + GFN2-xTB ALPB 溶剂化修正 (可选, 加性: E = E_UMA + (E_ALPB − E_gas))
```

## 安装（新机器三步）

```bash
# 1) oet 上游 + 本地补丁 + 装进的 Python 环境（默认用包内 conda-pack 环境）
bash setup.sh                       # 或:  MLP_ENV=/path/to/env bash setup.sh

# 2) 模型: 与 iEIP 侧共用同一份 uma-s-1p1.pt
mkdir -p assets/fairchem/checkpoints
ln -sf $(realpath ../MLP/UMA/uma-s-1p1.pt) assets/fairchem/checkpoints/uma-s-1p1.pt

# 3) 冒烟: 优化一个水分子
MLP_ENV=../envs/mlp_eip_pack bash scripts/run_opt.sh water.xyz --name water_opt
```

依赖：**ORCA ≥ 6**（ExtOpt/ProgExt 接口；本机用 6.1.1）、zlib/系统 OpenMPI（随 ORCA 安装带）。
Python 侧（fairchem/torch/ase）已在包内 conda-pack 环境里，或按 `../README.md` 重建。

## 用法

```bash
# 几何优化（中间体）
bash scripts/run_opt.sh   mol.xyz        --name mol_opt   [--solvent toluene]

# NEB-TS 找过渡态（两端点原子数一致）
bash scripts/run_nebts.sh reactant.xyz product.xyz --name ts1 [--solvent THF] [--images 8]

# 过渡态精修（ORCA OptTS，从 TS 初猜出发）
bash scripts/run_ts.sh    ts_guess.xyz   --name ts1_refine

# 数值频率验证（0 虚频=极小点 / 1 虚频=TS）
bash scripts/run_freq.sh  ts1.xyz        --name ts1_freq
```

产物在 `jobs/<name>/`：ORCA `.inp/.out`、优化轨迹、能量梯度。

**前台跑之前先起常驻服务**（推荐；脚本会自动探测，没服务就退回 standalone，
但那样每次调用都要重载 1.1 G 模型 ≈ 10 s/次）：

```bash
bash scripts/start_server.sh -n 6          # 用 6 个核算 UMA
```

**投 SLURM**（服务在作业内自启、跑完自动关，不用手动起）：

```bash
bash scripts/sub_orca_uma.sh opt   mol.xyz --name mol_opt
bash scripts/sub_orca_uma.sh nebts A.xyz B.xyz --name ts1 --images 8
bash scripts/sub_orca_uma.sh freq  ts1.xyz --name ts1_freq
#  默认 8核/16G/48h (UMA 服务吃 CPUS-1 核, ORCA 只做驱动占 1 核)
#  改资源: SLURM_CPUS=16 SLURM_MEM=32G ... ; 追加 sbatch 参数用 "--" 分隔
```

## 服务模式两个坑（本机实测踩过）

1. **`oet_server` 会忽略 `--cachedir` / `--offline`**（只有 standalone 的 `oet_uma` 解析它们）。
   服务端找模型用的是环境变量 **`FAIRCHEM_CACHE_DIR`** —— `start_server.sh` 已经替你
   `export` 了（值 = `UMA_CACHE`），自己手敲启动命令时别忘了。
2. **ORCA 的 `%pal nprocs` 会被当成"向服务端要几个核"**，超过服务端的 `-n` 就直接报
   `Requested N cores but only M total available`。服务模式下 ORCA 只是驱动，
   **nprocs 给 1 就够**——`jobs.py` 在服务模式下会自动设成 1（`run_ts.sh`/`run_nebts.sh`
   本来就是 1）；手写 ORCA 输入时注意这条。

## 换机器要设的环境变量

| 变量 | 默认 | 说明 |
|------|------|------|
| `ORCA_BIN` | `/opt/orca/current/orca` | ORCA 主程序 |
| `MLP_ENV` | `../envs/mlp_eip_pack` | Python 环境（oet 装在这里） |
| `UMA_MODEL` | `../MLP/UMA/uma-s-1p1.pt` | UMA 权重 |
| `UMA_CACHE` | `./assets/fairchem` | fairchem 离线缓存目录（要含 `checkpoints/uma-s-1p1.pt`） |
| `XTB_BIN` | PATH 上的 `xtb` | 只有用 `--solvent` 时才需要 |
| `OET_BIN` / `OET_PYTHON` | `./bin` / MLP_ENV | oet wrapper 目录与解释器 |
| `EIP_JOBS` | `./jobs` | 作业输出根目录 |
| `OET_HOST` | `127.0.0.1` | oet_server 监听地址 |
| `ORCA_UMA_CONFIG` | `config/config.yaml` | 换一份配置 |

全部集中在 [config/config.yaml](config/config.yaml)，都支持 `${VAR:-默认值}` 展开。

## 本机验证记录（2026-10-13）

- 用一份 1.1 G 模型（软链进 `assets/fairchem/checkpoints/`）+ 新起的常驻服务，
  在 G09 之外实测了整条链路：**ORCA `! ExtOpt OPT` 驱动 UMA，水分子 5 个循环收敛**
  （`THE OPTIMIZATION HAS CONVERGED`）。
- 交叉验证：ORCA 从服务拿到的能量 `-76.4336 Hartree` = `-2079.87 eV`，
  与直接跑 UMA（`MlpCalculator`）得到的 `-2079.865 eV` 一致。
- 上面两个坑（`--cachedir` 被忽略、nprocs 限量）都是这次实测踩出来的。

## 目录内容

```
setup.sh                 ← clone 上游 oet + 打补丁 + 装依赖（有已存在 oet 时会给保护）
patches/oet-local.patch  ← 本地补丁（离线模型加载 + GFN2-xTB ALPB 溶剂化 + xtb 路径）
config/config.yaml       ← 全部路径/资源参数
bin/                     ← oet wrapper（oet_uma 单次调用 / oet_server+oet_client 常驻模式）
scripts/                 ← run_opt / run_ts / run_nebts / run_freq / start_server / sub_orca_uma
src/uma_workflow/        ← 配置/输入生成/作业运行（Python 包）
docs/workflow.md         ← 原使用手册
examples/ts2a/           ← 论文 Ir-PCP 例子的说明
tests/                   ← 单元测试 (PYTHONPATH=src pytest tests/)
README_original.md       ← 整理前的原始说明（含论文复现对拍结果）
```

**不入库**：`vendor/`（setup.sh 现取的上游源码）、`assets/`（1.1G 模型）、`jobs/`（产物）。

## 许可

- `patches/oet-local.patch` 作用于上游 [faccts/orca-external-tools](https://github.com/faccts/orca-external-tools)（**GPL-3.0**）。
  setup.sh 从上游 clone 后打补丁，不在本仓库内分发上游代码。
- ORCA 本身是商业软件（配套 oet 另有条款），请自行确保授权。
