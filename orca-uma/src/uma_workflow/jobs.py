"""Job preparation and launching for UMA-driven ORCA calculations."""
from __future__ import annotations   # 兼容 Python 3.9 (注解延迟求值)

import shutil
import subprocess
from pathlib import Path

from .config import load_config
from .inputs import build_orca_input


def prepare_job(
    name: str,
    xyz_path: Path,
    *,
    job: str = "opt",
    solvent: str | None = None,
    config=None,
) -> Path:
    """Prepare a job directory with the ORCA input file.

    Returns the job directory path.
    """
    cfg = config or load_config()
    job_dir = Path(cfg.jobs.base_dir) / name
    job_dir.mkdir(parents=True, exist_ok=True)

    # Copy structure
    xyz_copy = job_dir / "structure.xyz"
    shutil.copy2(xyz_path, xyz_copy)

    # Write ORCA input
    inp = build_orca_input(
        xyz_copy,
        base_name=name,
        job=job,
        solvent=solvent,
        nprocs=cfg.orca.nprocs,
        maxcore=cfg.orca.maxcore,
        oet_script=Path(cfg.paths.oet_bin) / "oet_uma",
        cachedir=cfg.paths.get("model_cache"),
        offline=True,
    )
    inp_path = job_dir / f"{name}.inp"
    inp_path.write_text(inp)
    return job_dir


def run_job(job_dir: Path, config=None) -> subprocess.CompletedProcess:
    """Run an ORCA job in the given directory (blocking)."""
    cfg = config or load_config()
    inp = next(job_dir.glob("*.inp"))
    return subprocess.run(
        [cfg.paths.orca, str(inp.name)],
        cwd=job_dir,
        capture_output=True,
        text=True,
    )


def run_job_background(job_dir: Path, log_path: Path, config=None) -> subprocess.Popen:
    """Run an ORCA job in the background, streaming output to log_path."""
    cfg = config or load_config()
    inp = next(job_dir.glob("*.inp"))
    log_file = open(log_path, "w")
    return subprocess.Popen(
        [cfg.paths.orca, str(inp.name)],
        cwd=job_dir,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
