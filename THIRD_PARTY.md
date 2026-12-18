# 第三方组件、许可与引用

除本课题组原创的 iEIP 外，本仓库的 UMA 适配工作流依赖或改编了下列第三方工作。各组件版权归其作者所有；
本文件不是法律意见，正式投稿/再分发前请核对上游最新条款。

## UMA 模型（`MLP/UMA/uma-s-1p1.pt` 等模型权重）— 发表前必读

- 发布：Meta FAIR Chemistry，Hugging Face 仓库 <https://huggingface.co/facebook/UMA>（**gated / manual approval**）。
- 许可：**FAIR Chemistry License v1**（Last Updated: May 14, 2025），随附 FAIR Chemistry Acceptable Use Policy。
  **不是 MIT，也不是 OSI 开源许可。**
- 获取：需注册 Hugging Face 账号，在模型页申请访问并接受上述协议；获批后才能下载。
- 本仓库 **不包含** 模型权重（`*.pt` 已在 `.gitignore` 中），也不要将其提交到 GitHub。
- 再分发：若向第三方提供权重或其衍生作品，只能按同一协议提供，并须附上协议副本（§1.b.i）。
- **发表**：若将基于该 Materials 的研究结果提交发表，必须在论文中致谢/声明使用了该 Materials（§1.b.ii）。
  例：`We acknowledge the use of the UMA model from Meta FAIR Chemistry.`
- 引用：Quirion et al., *ACS Catal.* **2026**, *16*, 8053–8066。

## fairchem / fairchem-core

- 仓库：<https://github.com/facebookresearch/fairchem>
- 许可：**MIT**（`LICENSE.md`，Copyright (c) Meta Platforms, Inc. and affiliates）。
- 本项目通过 `env/mlp_eip_env.yml` / `env/mlp_eip_pip_freeze.txt` 固定 `fairchem-core==2.14.0`；
  fairchem 代码为 MIT，**模型 checkpoint 的许可另算**（见上一节）。
- 上游说明：“fairchem is available under a MIT License. Models/checkpoint licenses vary by application area.”

## iEIP（本课题组原创工作）

- 论文：Yangqiu Liu, Hexiang Qi, Ming Lei, *Improved Elastic Image Pair Method for Finding Transition States*,
  *J. Chem. Theory Comput.* **2023**, *19* (8), 2410–2417. DOI: <https://doi.org/10.1021/acs.jctc.3c00151>。
- `iEIP/`、`iEIP-gauss/` 中的 iEIP 原始实现由本课题组提出并开发，对 NumPy 2 等的兼容修改亦由本课题组完成；
  `iEIP_mlp.py`、`MlpCalculator.py`、`XtbCalculator.py`、`scripts/` 等是 KB-38 为接入 UMA 等工作流所做的适配。
- iEIP 属于课题组的原创工作，随本仓库公开以及后续发表**无需再向第三方取得 iEIP 代码许可**。
- 引用时请使用上面的论文信息；如需在论文中描述本仓库的 MLP 工作流，也欢迎同时引用本仓库。

## 其他

| 组件 | 形式 | 许可 | 链接 |
|------|------|------|------|
| LME (Layered Molecular Editor) | 不包含，可选外部输入工具 | Apache-2.0 | <https://github.com/Minglab-BUCT/LME> |
| orca-external-tools | `orca-uma/setup.sh` 在运行时从上游克隆；本仓库仅带补丁 `orca-uma/patches/oet-local.patch` | GPL-3.0 | <https://github.com/faccts/orca-external-tools> |
| ORCA | 不包含，需自行取得授权 | 商业软件 | <https://www.faccts.de/orca/> |
| Gaussian | 不包含，需自行取得授权 | 商业软件 | <https://gaussian.com/> |
| Sella | pip 依赖，不包含 | 见上游仓库 | <https://github.com/sellaorg/sella> |

本仓库新增的适配代码目前未附统一许可证；如需开源复用，请作者补充 `LICENSE`（并保留上述第三方声明）。
