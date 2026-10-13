"""ORCA input file generation for UMA-driven calculations.

The ORCA `ExtOpt` interface runs optimization / NEB-TS / numerical
frequency jobs using an external program (here: UMA via orca-external-tools)
for energies and gradients.
"""
from __future__ import annotations   # 兼容 Python 3.9 (注解延迟求值)

from pathlib import Path


def build_orca_input(
    xyz_path: Path,
    base_name: str,
    *,
    job: str = "opt",           # opt | neb-ts | freq | goat
    solvent: str | None = None,  # ALPB solvent or None (gas phase)
    nprocs: int = 4,
    maxcore: int = 2000,
    oet_script: Path,
    extra_keywords: str = "",
    cachedir: str | None = None,  # fairchem 模型缓存 (--cachedir)
    offline: bool = True,         # --offline, 避免连 HuggingFace
    server: str | None = None,    # "host:port" → 走常驻服务 (--cachedir 由服务端持有)
) -> str:
    """Generate an ORCA input that drives UMA through oet wrappers.

    Parameters
    ----------
    xyz_path: Path
        Path to the XYZ structure file.
    base_name: str
        Base name used for all output files.
    job: str
        Job type keyword: "opt" (geometry optimization),
        "neb-ts" (nudged elastic band TS search), "freq" (numerical
        frequency), "goat" (conformer search).
    solvent: str | None
        ALPB solvent name passed to the UMA wrapper (additive GFN2-xTB
        solvation correction). None → gas phase.
    nprocs, maxcore: int
        ORCA parallel resources.
    oet_script: Path
        Absolute path to the wrapper script (oet_uma or oet_client).
    extra_keywords: str
        Additional ORCA keywords appended verbatim.

    Returns
    -------
    str
        Complete ORCA input file content.
    """
    job_keywords = {
        "opt": "ExtOpt OPT",
        "neb-ts": "ExtOpt NEB-TS",
        "freq": "ExtOpt NUMFREQ",
        "goat": "ExtOpt GOAT",
    }
    if job not in job_keywords:
        raise ValueError(f"Unknown job type '{job}'. Options: {list(job_keywords)}")

    ext_parts = []
    if server:
        # 常驻服务模式: 模型只加载一次, 每次调用不再重载 (1.1G, ~10 s)
        ext_parts.append(f"-b {server}")
    elif cachedir:
        ext_parts.append(f"--cachedir {cachedir}")
    if not server:
        ext_parts.append(f"--offline {offline}")
    if solvent and solvent.lower() != "none":
        ext_parts.append(f"--solvent {solvent}")

    return f"""# UMA-driven {job.upper()} calculation
# Model: uma-s-1p1 (OMol25), external potential via orca-external-tools
# Reference: Quirion et al., ACS Catal. 2026, 16, 8053-8066

! {job_keywords[job]} {extra_keywords}

%pal nprocs {nprocs} end
%maxcore {maxcore}

%method
  ProgExt "{oet_script}"
  Ext_Params "{' '.join(ext_parts)}"
end

%base "{base_name}"

* xyzfile 0 1 {xyz_path}
"""
