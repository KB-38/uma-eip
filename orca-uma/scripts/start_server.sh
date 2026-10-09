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

exec "$WF_ROOT/bin/oet_server" uma \
    --cachedir "$CACHE" \
    --offline True \
    -n "$NCORES" \
    -b "${OET_HOST:-127.0.0.1}:$PORT"
