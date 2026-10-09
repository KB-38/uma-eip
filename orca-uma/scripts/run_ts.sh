#!/bin/bash
# =============================================================================
# run_ts.sh — TS saddle-point refinement (ORCA ExtOpt OPTTS + UMA driver)
#
# Usage: run_ts.sh <ts_guess.xyz> [--solvent SOLVENT] [--name NAME]
#
# Refines a TS guess (e.g., DFT saddle point or NEB highest image) on the
# UMA PES using ORCA's eigenvector-following TS optimization. This matches
# the paper's workflow ("structures reoptimized from DFT with UMA-S").
#
# Requires the UMA calculation server: scripts/start_server.sh
# =============================================================================
set -euo pipefail

WF_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$WF_ROOT/src:${PYTHONPATH:-}"
# Python 环境: 优先 $MLP_ENV, 再退回包内 conda-pack 环境
PY=${MLP_ENV:-$WF_ROOT/../envs/mlp_eip_pack}/bin/python3
[ -x "$PY" ] || PY=$(command -v python3)
ORCA=${ORCA_BIN:-/opt/orca/current/orca}

XYZ="${1:?Usage: run_ts.sh <ts_guess.xyz> [--solvent SOLVENT] [--name NAME]}"; shift
SOLVENT=""
NAME=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --solvent) SOLVENT="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done
NAME="${NAME:-$(basename "$XYZ" .xyz)_ts}"

$PY - << PYEOF
from pathlib import Path
from uma_workflow.config import load_config

cfg = load_config()
job_dir = Path(cfg.jobs.base_dir) / "$NAME"
job_dir.mkdir(parents=True, exist_ok=True)
(Path(job_dir) / "ts_guess.xyz").write_text(Path("$XYZ").resolve().read_text())

solv = f" --solvent $SOLVENT" if "$SOLVENT" and "$SOLVENT" != "none" else ""

inp = f"""# TS saddle-point refinement, UMA external driver (server mode)
# Guess: DFT saddle point → eigenvector-following on the UMA PES
# Reference: Quirion et al., ACS Catal. 2026, 16, 8053 (SI: reoptimized from DFT)

! ExtOpt OPTTS

%pal nprocs 1 end
%maxcore 2000

%method
  ProgExt "{Path(cfg.paths.oet_bin) / 'oet_client'}"
  Ext_Params "-b {cfg.server.host}:{cfg.server.port} --cachedir {cfg.paths.model_cache} --offline True{solv}"
end

%base "$NAME"

* xyzfile 0 1 ts_guess.xyz
"""
(Path(job_dir) / f"$NAME.inp").write_text(inp)
print(f"Prepared: {Path(job_dir) / f'$NAME.inp'}")
PYEOF

cd "$WF_ROOT/jobs/$NAME"
"$ORCA" "$NAME.inp" 2>&1 | tee "$NAME.out.log"
echo "Job finished: $WF_ROOT/jobs/$NAME"
