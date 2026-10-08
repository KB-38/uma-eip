# UMA 模型文件放这里

模型权重 **不入 git 仓库**（1.1G，超过 GitHub 单文件 100M 限制），需要自己获取后放到本目录：

```
MLP/UMA/uma-s-1p1.pt
```

## 获取方式

1. **从旧机器/迁移包拷贝**（最快，推荐）：
   ```bash
   # 原 kebe 机器上在 /home/wkb/eip_uma_pkg/MLP/UMA/uma-s-1p1.pt
   scp old-host:/home/wkb/eip_uma_pkg/MLP/UMA/uma-s-1p1.pt ./MLP/UMA/
   ```
2. **从 HuggingFace 下载**（facebook/UMA）：
   ```bash
   pip install huggingface_hub
   export HF_ENDPOINT=https://hf-mirror.com     # 国内网络可用镜像
   huggingface-cli download facebook/UMA uma-s-1p1.pt --local-dir ./MLP/UMA
   ```
   或让 fairchem 自动下载后从 HuggingFace 缓存里把 `uma-s-1p1.pt` 拷过来：
   ```python
   from fairchem.core import pretrained_mlip
   pretrained_mlip.get_predict_unit("uma-s-1p1")   # 首次会下载到 ~/.cache/huggingface
   ```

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
