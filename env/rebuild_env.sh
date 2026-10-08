#!/bin/bash
#=============================================================================
# rebuild_env.sh — 从 mlp_eip_env.yml 重建 UMA/fairchem Python 环境
#
# 用途: 不想用 conda-pack 环境包 (4.3G) 时的备选路线。
#       若手头有 mlp_eip_conda_pack.tar.gz, 直接解压更快:
#         mkdir -p <repo>/envs/mlp_eip_pack
#         tar -xzf mlp_eip_conda_pack.tar.gz -C <repo>/envs/mlp_eip_pack
#       (conda-pack 环境免 conda, 直接改 PATH 就能用)
#
# 用法: bash rebuild_env.sh [环境名, 默认 mlp_eip]
# 要求: 可用的 conda/mamba; Python 3.10
#=============================================================================
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
ENV_NAME="${1:-mlp_eip}"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: 找不到 conda, 请先 source conda 的 shell hook" >&2
    exit 1
fi

echo ">>> 1/3 创建环境 $ENV_NAME (python 3.10)"
conda create -y -n "$ENV_NAME" python=3.10

PY="$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')"
echo "    python: $PY"

echo ">>> 2/3 按 pip freeze 安装依赖 (排除 oet / fairchem-core / ase, 它们单独装或来自 conda)"
conda run -n "$ENV_NAME" pip install -r <(grep -vE '^(oet|fairchem-core|ase)' "$HERE/mlp_eip_pip_freeze.txt")

echo ">>> 3/3 打 e3nn 序列化补丁 (torch 2.8+ 需要)"
E3NN_MIXIN=$("$PY" -c "import e3nn.util.codegen._mixin as m; print(m.__file__)")
cp "$HERE/e3nn_mixin_patched.py" "$E3NN_MIXIN"
echo "    已覆盖: $E3NN_MIXIN"

echo
echo "完成。使用方式:"
echo "  conda run -n $ENV_NAME python <repo>/iEIP/iEIP_mlp.py A.xyz B.xyz --model uma --model-path <repo>/MLP/UMA/uma-s-1p1.pt"
echo "或把 MLP_ENV 指向该环境的根目录:"
echo "  export MLP_ENV=\$(conda run -n $ENV_NAME python -c 'import sys,os; print(os.path.dirname(os.path.dirname(sys.executable)))')"
echo
echo "冒烟测试:"
echo "  \$MLP_ENV/bin/python -c 'import fairchem.core, torch, ase; print(\"ok\")'"
echo "  HF_HUB_OFFLINE=1 \$MLP_ENV/bin/python -c \"import sys; sys.path.insert(0,'<repo>/iEIP'); from MlpCalculator import Gaussian09; c=Gaussian09(model='uma', model_path='<repo>/MLP/UMA/uma-s-1p1.pt', device='cpu'); c._load_model(); print('UMA model loaded OK')\""
