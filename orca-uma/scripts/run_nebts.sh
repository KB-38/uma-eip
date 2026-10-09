#!/bin/bash
# =============================================================================
# run_nebts.sh — NEB-TS transition state search (ORCA + UMA external driver)
#
# Usage: run_nebts.sh <reactant.xyz> <product.xyz> [--solvent SOLVENT] [--name NAME]
#
# Reactant/product must have identical atom counts and ordering.
# Uses ORCA's %neb block; ORCA interpolates the band and refines the
# highest-energy image to the UMA saddle point (as in the paper).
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

REACT="${1:?Usage: run_nebts.sh <reactant.xyz> <product.xyz> [--solvent SOLVENT] [--name NAME]}"
PROD="${2:?Missing product xyz}"; shift 2
SOLVENT=""
NAME=""
IMAGES=8
while [[ $# -gt 0 ]]; do
    case "$1" in
        --solvent) SOLVENT="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --images) IMAGES="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done
NAME="${NAME:-$(basename "$REACT" .xyz)_nebts}"

$PY - << PYEOF
from pathlib import Path
from uma_workflow.config import load_config

cfg = load_config()
react = Path("$REACT").resolve()
prod = Path("$PROD").resolve()

n_r = int(react.read_text().splitlines()[0])
n_p = int(prod.read_text().splitlines()[0])
if n_r != n_p:
    raise SystemExit(f"Atom count mismatch: {n_r} vs {n_p} — NEB requires identical atoms")

job_dir = Path(cfg.jobs.base_dir) / "$NAME"
job_dir.mkdir(parents=True, exist_ok=True)
(Path(job_dir) / "reactant.xyz").write_text(react.read_text())
(Path(job_dir) / "product.xyz").write_text(prod.read_text())

solv = f" --solvent $SOLVENT" if "$SOLVENT" and "$SOLVENT" != "none" else ""

inp = f"""# NEB-TS transition state search, UMA external driver (server mode)
# Model: uma-s-1p1 (OMol25) — Quirion et al., ACS Catal. 2026, 16, 8053

! NEB-TS

%pal nprocs 1 end
%maxcore 2000

%neb
  Product "product.xyz"
  NImages $IMAGES
end

%method
  ProgExt "{Path(cfg.paths.oet_bin) / 'oet_client'}"
  Ext_Params "-b {cfg.server.host}:{cfg.server.port} --cachedir {cfg.paths.model_cache} --offline True{solv}"
end

%base "$NAME"

* xyzfile 0 1 reactant.xyz
"""
(Path(job_dir) / f"$NAME.inp").write_text(inp)
print(f"Prepared: {Path(job_dir) / f'$NAME.inp'}")
PYEOF

cd "$WF_ROOT/jobs/$NAME"
"$ORCA" "$NAME.inp" 2>&1 | tee "$NAME.out.log"
echo "Job finished: $WF_ROOT/jobs/$NAME"
