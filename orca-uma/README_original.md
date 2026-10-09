# UMA Workflow

**ORCA + UMA-S 机器学习势计算工作流** — 几何优化、NEB-TS 过渡态搜索、数值频率验证，支持 GFN2-xTB ALPB 溶剂化修正。

Reference: Quirion et al., *ACS Catal.* **2026**, 16, 8053–8066

---

## 架构

```
ORCA 6.1 (优化器/驱动)
   │  ExtOpt 接口 (opt / NEB-TS / NUMFREQ / GOAT)
   ▼
orca-external-tools (oet_uma wrapper)
   │  energia + gradient (Eh, Eh/bohr)
   ▼
UMA-S-1.1 (fairchem MLIP, OMol25 task)
   + GFN2-xTB ALPB 溶剂化修正 (可选, 加性)
```

- **模型**: `uma-s-1p1` 本地 checkpoint（已验证与论文的 `uma-s-1.1` 数值一致, SP MAE < 0.001 kcal/mol）
- **溶剂化**: E_total = E_UMA + (E_xTB_ALPB − E_xTB_gas)，能量与梯度同时修正（论文 fork 方案）

## 目录结构

```
uma-workflow/
├── README.md                 # 本文件
├── config/config.yaml        # 中央配置
├── bin/                      # oet wrapper 脚本 (oet_uma / oet_server / oet_client)
├── assets/fairchem/          # 模型缓存 (checkpoints/uma-s-1p1.pt)
├── src/uma_workflow/         # Python 包: 配置/输入生成/作业运行
├── scripts/                  # CLI 入口: run_opt.sh / run_nebts.sh / run_freq.sh
├── jobs/                     # 作业输出目录
├── tests/                    # 单元测试
├── examples/                 # 使用示例
├── orca-external-tools/      # 上游仓库 (本地补丁: 离线模型 + ALPB 溶剂化)
└── uma-solvation-fork/       # 论文作者 fork (ALPB 方案参考)
```

## 安装

```bash
# 1. Python 环境 (Python ≥ 3.11)
conda create -n oet python=3.11 -y
/home/wkb/miniconda3/envs/oet/bin/pip install -e orca-external-tools/
/home/wkb/miniconda3/envs/oet/bin/pip install -r orca-external-tools/requirements/uma.txt

# 2. 本地模型 (离线可用, 无需 HuggingFace)
cp /path/to/uma-s-1p1.pt assets/fairchem/checkpoints/

# 3. 依赖: xTB (仅溶剂化修正需要)
# conda install -c conda-forge xtb -y
```

## 使用

### 1. 几何优化

```bash
scripts/run_opt.sh structure.xyz --name my_opt
scripts/run_opt.sh structure.xyz --solvent toluene   # 带 ALPB 溶剂化
```

### 2. 过渡态搜索 (NEB-TS)

```bash
# reactant.xyz 和 product.xyz 必须原子数相同、顺序一致
scripts/run_nebts.sh reactant.xyz product.xyz --name my_ts
```

### 3. 频率验证

```bash
scripts/run_freq.sh structure.xyz --name my_freq
# 0 虚频 = 中间体 | 1 虚频 = 过渡态
```

### 4. 直接调用 ORCA（高级用法）

ORCA 输入模板：

```
! ExtOpt OPT

%pal nprocs 4 end
%maxcore 2000

%method
  ProgExt "/home/wkb/MLP/acscat/uma-workflow/bin/oet_uma"
  Ext_Params "--cachedir /home/wkb/MLP/acscat/uma-workflow/assets/fairchem --offline True --solvent toluene"
end

%base "job_name"

* xyzfile 0 1 structure.xyz
```

## 本地补丁说明

上游 `faccts/orca-external-tools` 的两处修改（`src/oet/calculator/uma.py`）：

1. **离线模型加载**: 无 HuggingFace 网络时，从 `<cache_dir>/checkpoints/<model>.pt` 直接加载 checkpoint
2. **ALPB 溶剂化**: 新增 `--solvent <name>` 参数，调用 GFN2-xTB 计算溶剂化修正
   （E = E_UMA + ΔE_solv，G = G_UMA + ΔG_solv，移植自论文作者 kevin-chem fork）

## 测试

```bash
PYTHONPATH=src /home/wkb/miniconda3/envs/oet/bin/python3 -m pytest tests/ -v
```

## 已验证的精度基准 (Cycle a, Ir-PCP)

| 计算类型 | MAE vs 论文 | 说明 |
|----------|-------------|------|
| SP on 相同几何 | < 0.001 kcal/mol | 模型与论文完全一致 |
| 中间体优化 | 0.06 kcal/mol | LBFGS/ORCA 优化收敛一致 |
| TS (论文鞍点几何 SP) | < 0.01 kcal/mol | 论文的 UMA-TS 即真实鞍点 |

**重要**: 新体系的 TS 必须做鞍点搜索（NEB-TS 或 eigenvector-following），
不能在 DFT TS 几何上直接做 UMA 单点 — 那会高估势垒 2–16 kcal/mol。
