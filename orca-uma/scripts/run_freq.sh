#!/bin/bash
# =============================================================================
# run_freq.sh — numerical frequency analysis (ORCA ExtOpt NUMFREQ driver)
#
# Usage: run_freq.sh <structure.xyz> [--solvent toluene] [--name job_name]
#
# Verifies stationary points: 0 imaginary = minimum, 1 imaginary = TS.
# =============================================================================
set -euo pipefail

WF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$WF_ROOT/src:${PYTHONPATH:-}"
# Python 环境: 优先 $MLP_ENV, 再退回包内 conda-pack 环境
PY=${MLP_ENV:-$WF_ROOT/../envs/mlp_eip_pack}/bin/python3
[ -x "$PY" ] || PY=$(command -v python3)

XYZ="${1:?Usage: run_freq.sh <structure.xyz> [--solvent SOLVENT] [--name NAME]}"; shift
SOLVENT=""
NAME=""
USE_SERVER="None"        # None = 自动探测常驻服务; False = 强制 standalone
while [[ $# -gt 0 ]]; do
    case "$1" in
        --solvent) SOLVENT="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --standalone) USE_SERVER="False"; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done
NAME="${NAME:-$(basename "$XYZ" .xyz)_freq}"

$PY - << PYEOF
from pathlib import Path
from uma_workflow.jobs import prepare_job, run_job
job_dir = prepare_job("$NAME", Path("$XYZ").resolve(), job="freq",
                      solvent="$SOLVENT" or None,
                      use_server={"auto" if "$USE_SERVER" == "None" else
                                  ("yes" if "$USE_SERVER" == "True" else "no")})
result = run_job(job_dir)
print(result.stdout[-4000:] if result.stdout else "")
if result.returncode != 0:
    print("STDERR:", result.stderr[-2000:])
    raise SystemExit(result.returncode)
print(f"Job finished: {job_dir}")
PYEOF
