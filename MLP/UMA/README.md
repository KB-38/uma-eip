# UMA 模型文件放这里

模型权重 **不入 git 仓库**（`uma-s-1p1.pt` 约 1.1 GB，超过 GitHub 单文件 100 MB 限制），
也不随本仓库分发。本项目（`fairchem-core==2.14.0`）默认使用 `uma-s-1p1`，需要自己获取后放到：

```
MLP/UMA/uma-s-1p1.pt
```

## 许可（下载前必读）

UMA 权重 **不是 MIT/开源许可**，而是 **FAIR Chemistry License v1**（Last Updated: May 14, 2025）
下的 **gated（需申请）** 模型：

- 先在 https://huggingface.co/facebook/UMA 登录并申请访问，接受 FAIR Chemistry License v1
  和 Acceptable Use Policy；获批后才能下载。
- 权重不得提交到本仓库或公开转载；若向第三方提供权重或其衍生作品，只能按同一协议提供
  并附上协议副本（§1.b.i）。
- 若发表基于 UMA 的研究结果，**必须在论文中致谢/声明使用了该 Materials**（§1.b.ii）。
  例：`We acknowledge the use of the UMA model from Meta FAIR Chemistry.`
- 完整条款见 Hugging Face 模型页；摘要与引用见仓库根目录 [THIRD_PARTY.md](../../THIRD_PARTY.md)。

## 获取方式

1. **通过 Hugging Face 官方仓库下载**（需先完成上面的申请并登录）：
   ```bash
   pip install huggingface_hub
   huggingface-cli login
   huggingface-cli download facebook/UMA checkpoints/uma-s-1p1.pt --local-dir ./MLP/UMA
   mv ./MLP/UMA/checkpoints/uma-s-1p1.pt ./MLP/UMA/uma-s-1p1.pt
   ```
   国内网络无法直连时，`export HF_ENDPOINT=https://hf-mirror.com` 可作为镜像入口，
   但**仍需先在官方仓库接受上述许可**，并请自行确认镜像可信。
2. **让 fairchem 自动下载**（同样需先完成申请并 `huggingface-cli login`）：
   ```python
   from fairchem.core import pretrained_mlip
   pretrained_mlip.get_predict_unit("uma-s-1p1")   # 首次会下载到 ~/.cache/huggingface
   ```
   之后可从缓存快照里把 `checkpoints/uma-s-1p1.pt` 拷到本目录
   （`find ~/.cache/huggingface -name 'uma-s-1p1.pt'`）。
3. **已有来自合法来源的权重**（例如此前自己下载过）：直接放到 `MLP/UMA/uma-s-1p1.pt` 即可。

## 其他文件

- `run_uma.py` — 参考脚本：UMA 单点/优化/NEB 用法
- `run_neb.py` — 参考脚本：ASE NEB 用 UMA 找 MEP

## 校验

放好后测一下（用仓库根目录的 conda-pack 环境或重建的环境）：

```bash
HF_HUB_OFFLINE=1 envs/mlp_eip_pack/bin/python - <<'EOF'
import sys; sys.path.insert(0, 'iEIP')
from MlpCalculator import Gaussian09
calc = Gaussian09(model='uma', model_path='MLP/UMA/uma-s-1p1.pt', device='cpu')
calc._load_model(); print('UMA model loaded OK')
EOF
```
