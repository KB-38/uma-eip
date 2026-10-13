#!/bin/bash
#=============================================================================
# setup.sh — 在目标机上装好「ORCA 驱动 UMA」这套
#
# 做三件事:
#   1. clone 上游 orca-external-tools (pin 到本仓库验证过的 commit) 到 ./vendor/
#   2. 打上本地补丁 patches/oet-local.patch (离线模型加载 + GFN2-xTB ALPB 溶剂化)
#   3. 装进指定的 Python 环境, 并把 bin/oet_* 的 shebang 指到该环境
#
# 用法:
#   bash setup.sh [Python 环境路径]          # 默认 $MLP_ENV, 再退回包内 conda-pack 环境
#   MLP_ENV=/path/to/env bash setup.sh
#
# 要求: ORCA >= 6 (ExtOpt/ProgExt 接口)、git、目标 Python 环境里有 ase/fairchem/torch
#=============================================================================
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

# 本仓库验证过的上游 commit (2026-08-11); 换版本时改这里并重跑
OET_REPO="https://github.com/faccts/orca-external-tools.git"
OET_COMMIT="${OET_COMMIT:-25d31f8}"

VENV="${1:-${MLP_ENV:-$REPO/envs/mlp_eip_pack}}"
PY="$VENV/bin/python3"
VENDOR="$HERE/vendor/orca-external-tools"

if [ ! -x "$PY" ]; then
    echo "ERROR: 找不到 Python 环境: $PY" >&2
    echo "       用法: bash setup.sh /path/to/env   或  export MLP_ENV=/path/to/env" >&2
    exit 1
fi
echo ">>> Python 环境: $PY  ($("$PY" --version 2>&1))"

# ---- 保护: 别覆盖环境里已有的 oet 安装 (可能是别的项目在用) ----
_OET_SHOW=$("$PY" -m pip show oet 2>/dev/null || true)
EXISTING_OET=$(printf '%s\n' "$_OET_SHOW" | awk -F': ' '/^Editable project location/ {print $2}' | head -1)
[ -z "$EXISTING_OET" ] && EXISTING_OET=$(printf '%s\n' "$_OET_SHOW" | awk -F': ' '/^Location/ {print $2}' | head -1)
if [ -n "$EXISTING_OET" ] && [ "$EXISTING_OET" != "$VENDOR" ] && [ -z "${OET_FORCE:-}" ]; then
    echo "ERROR: 该环境里已有一个 oet 安装, 指向别处:" >&2
    echo "         $EXISTING_OET" >&2
    echo "       继续会把它覆盖成 $VENDOR —— 如果那个安装还有别的项目在用, 会打断它们。" >&2
    echo "       换一个环境:  bash setup.sh /path/to/another/env" >&2
    echo "       确实要覆盖:  OET_FORCE=1 bash setup.sh \"$VENV\"" >&2
    exit 1
fi

# ---- 1. 取上游源码 ----
mkdir -p "$HERE/vendor"
if [ -d "$VENDOR/.git" ]; then
    echo ">>> 已有 vendor 副本, 更新到 $OET_COMMIT"
    git -C "$VENDOR" fetch --quiet origin "$OET_COMMIT" 2>/dev/null || true
    git -C "$VENDOR" checkout --quiet "$OET_COMMIT"
else
    echo ">>> clone $OET_REPO"
    rm -rf "$VENDOR"
    git clone --quiet "$OET_REPO" "$VENDOR"
    git -C "$VENDOR" checkout --quiet "$OET_COMMIT"
fi
echo "    commit: $(git -C "$VENDOR" rev-parse --short HEAD)"

# ---- 2. 打补丁 ----
echo ">>> 应用 patches/oet-local.patch"
if git -C "$VENDOR" apply --check "$HERE/patches/oet-local.patch" 2>/dev/null; then
    git -C "$VENDOR" apply "$HERE/patches/oet-local.patch"
    echo "    已应用"
elif git -C "$VENDOR" apply --reverse --check "$HERE/patches/oet-local.patch" 2>/dev/null; then
    echo "    已经打过, 跳过"
else
    echo "ERROR: 补丁打不上 (上游版本变了?)" >&2
    echo "       手动处理: cd vendor/orca-external-tools && patch -p1 < ../../patches/oet-local.patch" >&2
    exit 1
fi

# ---- 3. 安装 + 指向环境 ----
echo ">>> pip install -e vendor/orca-external-tools"
"$PY" -m pip install -e "$VENDOR" --quiet

echo ">>> 修正 bin/oet_* 的 shebang → $PY"
for f in "$HERE"/bin/oet_*; do
    sed -i "1s|^#!.*|#!$PY|" "$f"
    chmod +x "$f"
done

# 生成 bin 的其它两个软链入口(oet_uma 已存在); 若上游脚本名不同, 手动对应即可
echo
echo "=============================================="
echo " 安装完成。下一步:"
echo "   1) 模型文件放到 ${UMA_MODEL:-$REPO/MLP/UMA/uma-s-1p1.pt}"
echo "   2) 冒烟测试 (水分子, 分钟级):"
echo "        MLP_ENV=$VENV bash scripts/run_opt.sh <一个水的 xyz> --name water_opt"
echo "   3) 起 server (推荐, 避免每次调用重载模型):"
echo "        bash scripts/start_server.sh -n 4"
echo "   4) NEB-TS 找过渡态 / 频率验证:"
echo "        bash scripts/run_nebts.sh reactant.xyz product.xyz --name ts1"
echo "        bash scripts/run_freq.sh ts1.xyz --name ts1_freq"
echo "=============================================="
