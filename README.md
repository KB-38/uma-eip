<p align="center">
  <img src="docs/assets/banner.svg" alt="UMA × iEIP — transition-state discovery at machine-learning speed" width="100%">
</p>

<h1 align="center">UMA × iEIP</h1>

<p align="center">
  <strong>用 UMA 机器学习势加速 iEIP 过渡态初猜，再把最终答案交给 DFT。</strong><br>
  <sub>Fast transition-state discovery for 100+ atom transition-metal complexes</sub>
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="UMA-S-1.1" src="https://img.shields.io/badge/model-UMA--S--1.1-7C3AED">
  <img alt="ORCA / Gaussian" src="https://img.shields.io/badge/QM-ORCA%20%7C%20Gaussian-2563EB">
  <img alt="SLURM" src="https://img.shields.io/badge/HPC-SLURM-0EA5E9">
  <a href="THIRD_PARTY.md"><img alt="License notes" src="https://img.shields.io/badge/license-see%20notes-64748B"></a>
</p>

> [!TIP]
> **一句话**：输入反应物/产物两个 `.xyz` → UMA/xTB 势能面上的 iEIP TS 初猜 → Sella 精修成一阶鞍点 → UMA 数值 Hessian → ORCA DFT 验证。**UMA 负责快，Sella 负责准，DFT 负责最终答案。**

## 为什么是 UMA × iEIP

传统 iEIP 每一步能量、力、Hessian 都要做一次 DFT，对 100 原子级过渡金属配合物成本很高。本仓库把 iEIP 接入 **UMA（Universal Models for Atoms）** 机器学习势，并补上从初猜到 DFT 验证的完整闭环：

- **快**：UMA / xTB / MACE 势能面上的 iEIP 搜索，把能量、力、Hessian 的成本从 DFT 的小时级降到秒–分钟级。
- **准**：iEIP 后接 Sella 真一阶鞍点精修；UMA 数值 Hessian 转成 ORCA `.hess`，交给 DFT OptTS 收口。
- **全**：三条可选路线（iEIP-MLP、iEIP + ORCA/Gaussian、ORCA 驱动 UMA），配好 SLURM 提交、引擎体检和批量精修脚本。

## 工作流

```mermaid
flowchart LR
    inp["A.xyz + B.xyz"] --> eip["iEIP · UMA / xTB<br/>TS 初猜"]
    eip --> sella["Sella<br/>一阶鞍点精修"]
    sella --> hess["UMA 数值 Hessian<br/>→ ORCA .hess"]
    hess --> dft["ORCA DFT OptTS<br/>最终验证"]

    classDef accent fill:#ede9fe,stroke:#8b5cf6,stroke-width:2px,color:#111827;
    class eip,sella,hess accent;
```

| 路线 | 做什么 | 适合 |
|:---|:---|:---|
| **A · MLP 快线** | iEIP → Sella → UMA Hessian → DFT OptTS | 主力：大体系 TS 初猜 |
| **B · QM 搜索** | iEIP 直接驱动 ORCA / Gaussian 的 DFT 面 | 小体系或需要 DFT 直接搜索 |
| **C · ORCA × UMA** | ORCA 的 Opt / OptTS / NEB-TS / NumFreq 跑 UMA 面 | 论文复现路线 |

> 引擎怎么选、每一步怎么跑：见 **[使用手册](docs/usage.md)**。

## 快速开始

以下命令默认在仓库根目录执行。

### 1 · 环境

```bash
# 推荐：解压原机器的 conda-pack（x86_64 Linux，glibc ≥ 2.34），免 conda
tar -xzf /path/to/mlp_eip_conda_pack.tar.gz -C envs/mlp_eip_pack
export MLP_ENV="$PWD/envs/mlp_eip_pack"
export HF_HUB_OFFLINE=1

# 或从 yml 重建：bash env/rebuild_env.sh mlp_eip
```

### 2 · UMA 权重

UMA 权重**不随仓库分发**。请先在 [facebook/UMA](https://huggingface.co/facebook/UMA) 登录、申请访问并接受 **FAIR Chemistry License v1**，再下载：

```bash
huggingface-cli login
huggingface-cli download facebook/UMA checkpoints/uma-s-1p1.pt --local-dir ./MLP/UMA
mv ./MLP/UMA/checkpoints/uma-s-1p1.pt ./MLP/UMA/uma-s-1p1.pt
```

细节与镜像说明见 [MLP/UMA/README.md](MLP/UMA/README.md)。只用 xTB 时无需安装 UMA 权重。

### 3 · 跑一个 TS

```bash
python3 scripts/test_engine.py --engine uma      # 先体检
./scripts/sub_uma_eip --engine uma A.xyz B.xyz   # 投 SLURM 作业

# 无 SLURM：/path/to/uma-eip/iEIP/run_iEIP_mlp A.xyz B.xyz
```

> [!IMPORTANT]
> 两个输入的原子顺序必须一致；第二行写 `charge=0 spin=2`，例如 `charge=0 spin=2`。

## 实测速览

| 检验 | 结果 |
|:---|:---|
| Sella 精修（117 个候选） | **116 / 117** 收敛为真一阶鞍点 |
| 12 个组合的能垒排序 vs DFT | Pearson **r = 0.977**，MAE **81 meV** |
| UMA TS 初猜 → ORCA DFT OptTS | 100 循环内梯度 MAX **1.31e-2 → 1.86e-4 Eh/bohr** |
| 625 个 Co 催化体系组合 | **384** 收敛 / 230 未收敛 / 11 崩溃 |

> [!WARNING]
> **UMA 给的是初猜，不是 TS。** MLP 能垒会系统性高估（约 1.5×）：能垒排序可信，报数必须 DFT。完整数据、成本与失败模式见 **[实测数据与已知边界](docs/results.md)**。

## 仓库导航

| 目录 | 作用 |
|:---|:---|
| [`iEIP/`](iEIP/) | iEIP 主程序、ORCA 接口与 MLP 快驱动（`iEIP_mlp.py`） |
| [`iEIP-gauss/`](iEIP-gauss/) | Gaussian 09/16 驱动、示例与文档 |
| [`orca-uma/`](orca-uma/) | ORCA 驱动 UMA 的 Opt / OptTS / NEB-TS / 频率工作流 |
| [`scripts/`](scripts/) | SLURM 提交、Sella 精修、UMA Hessian、引擎体检 |
| [`env/`](env/) | 环境文件与重建脚本 |
| [`MLP/UMA/`](MLP/UMA/) | UMA 模型放置说明与参考脚本 |
| [`examples/`](examples/) | 示例反应物/产物 `.xyz`（约 100 原子 Co 配合物） |

**文档**：[使用手册](docs/usage.md) · [实测数据与已知边界](docs/results.md) · [许可与第三方组件](THIRD_PARTY.md) · [MLP/UMA 说明](MLP/UMA/README.md) · [orca-uma 说明](orca-uma/README.md) · [Gaussian 说明](iEIP-gauss/README.md)

<details>
<summary><b>输入格式示例</b></summary>

```text
100
charge=0 spin=2
Co    0.000000   0.000000   0.000000
...
```

原子顺序必须一致。`scripts/inp2xyz.py` / `scripts/gjf2xyz.py` 可从 ORCA `.inp` / Gaussian `.gjf` 转成 xyz。

</details>

## 引用

如果本工作流对你的研究有帮助，请引用它基于的工作：

- **iEIP** — Liu, Qi & Lei, *J. Chem. Theory Comput.* **2023**, 19, 2410–2417. [10.1021/acs.jctc.3c00151](https://doi.org/10.1021/acs.jctc.3c00151)
- **UMA** — Quirion et al., *ACS Catal.* **2026**, 16, 8053–8066.
- **Sella** — *J. Chem. Theory Comput.* **2022**, 18, 3027–3040.

<details>
<summary>iEIP BibTeX</summary>

```bibtex
@article{liu2023ieip,
  title   = {Improved Elastic Image Pair Method for Finding Transition States},
  author  = {Liu, Yangqiu and Qi, Hexiang and Lei, Ming},
  journal = {Journal of Chemical Theory and Computation},
  year    = {2023},
  volume  = {19},
  number  = {8},
  pages   = {2410--2417},
  doi     = {10.1021/acs.jctc.3c00151}
}
```

</details>

## 许可与署名

- **iEIP 原始实现**（`iEIP/`、`iEIP-gauss/`）是本课题组自己的工作（Liu, Qi & Lei, JCTC 2023）；在本仓库公开和发表无需再向第三方取得许可。
- **本仓库的 UMA/MLP 适配代码**由 KB-38 维护；目前仓库未附统一的开源许可证，公开可见不代表自动授予再分发许可。
- **UMA 模型权重**不随仓库分发；使用前须接受 **FAIR Chemistry License v1**。使用 UMA 的论文须按该协议 §1.b.ii 致谢，示例：`We acknowledge the use of the UMA model from Meta FAIR Chemistry.` 不得把 `*.pt` 提交到仓库或公开转载。
- **第三方组件**：fairchem 为 MIT；LME 为 Apache-2.0；orca-external-tools 为 GPL-3.0；ORCA 与 Gaussian 为商业软件，需自备授权。详见 [THIRD_PARTY.md](THIRD_PARTY.md)。

---

<p align="center"><sub>Maintained by <a href="https://github.com/KB-38">KB-38</a> · Questions & ideas: open an issue.</sub></p>
