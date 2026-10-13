#!/bin/bash
# =============================================================================
# start_server.sh — start the persistent UMA calculation server
#
# Loads the 1.2 GB model ONCE and serves energy/gradient requests on
# 127.0.0.1:8888. ORCA jobs use oet_client as ProgExt and forward all
# calculations here — avoids re-loading the model for every ORCA call.
#
# Usage: start_server.sh [-n cores] [-p port]
# =============================================================================
set -euo pipefail

WF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NCORES=4
PORT=8888
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n) NCORES="$2"; shift 2 ;;
        -p) PORT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

CACHE=${UMA_CACHE:-$WF_ROOT/assets/fairchem}
# 用装 oet 的那个环境跑 (不依赖 bin/oet_server 的 shebang)
PY=${MLP_ENV:-$WF_ROOT/../envs/mlp_eip_pack}/bin/python3
[ -x "$PY" ] || PY=$(command -v python3)

# 重要: **服务模式下 oet_server 会忽略 --cachedir / --offline**（只有 standalone 的
# oet_uma/oet_client 才解析它们）。服务端找模型的路径是环境变量 FAIRCHEM_CACHE_DIR
# （见 oet/calculator/uma.py 的 DEFAULT_CACHE_DIR），所以这里必须 export。
# 目录下要有 checkpoints/<模型名>.pt —— 本仓库用软链指到 MLP/UMA/uma-s-1p1.pt 即可。
export FAIRCHEM_CACHE_DIR="$CACHE"
export HF_HUB_OFFLINE=1
export HUGGINGFACE_HUB_OFFLINE=1

exec "$PY" "$WF_ROOT/bin/oet_server" uma \
    --cachedir "$CACHE" \
    --offline True \
    -n "$NCORES" \
    -b "${OET_HOST:-127.0.0.1}:$PORT"
