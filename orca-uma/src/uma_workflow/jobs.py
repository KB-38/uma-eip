"""Job preparation and launching for UMA-driven ORCA calculations."""
from __future__ import annotations   # 兼容 Python 3.9 (注解延迟求值)

import shutil
import subprocess
import urllib.request
from pathlib import Path

from .config import load_config
from .inputs import build_orca_input


def server_alive(host: str, port, timeout: float = 0.5) -> bool:
    """探测 oet_server 是否在跑 (它有 /healthz 接口)。"""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/healthz",
                                    timeout=timeout):
            return True
    except Exception:
        return False


def resolve_server(cfg, use_server=None):
    """决定是否走常驻服务。

    use_server: None=按配置 (auto: 探活后才用) | False/True 强制
    返回 "host:port" 或 None (None = standalone 模式, 每次调用重载模型)。
    """
    if use_server is None:
        use_server = cfg.server.get("use_server", "auto") if hasattr(cfg, "server") else "auto"
    if use_server in (False, "no", "false"):
        return None
    host, port = cfg.server.host, cfg.server.port
    if use_server is True or use_server in ("yes", "true"):
        return f"{host}:{port}"
    # auto: 服务在跑就用, 否则退回 standalone (并提示)
    if server_alive(host, port):
        return f"{host}:{port}"
    print("[uma_workflow] 未检测到 oet_server (%s:%s) —— 退回 standalone 模式, "
          "每次调用会重载模型 (~10 s/次)。建议先跑 scripts/start_server.sh"
          % (host, port))
    return None


def prepare_job(
    name: str,
    xyz_path: Path,
    *,
    job: str = "opt",
    solvent: str | None = None,
    config=None,
    use_server=None,        # None=auto | True/False 强制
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

    server = resolve_server(cfg, use_server)
    script = "oet_client" if server else "oet_uma"   # client=常驻服务, uma=独立进程

    # 服务模式下 ORCA 只是驱动: 它把 %pal nprocs 转成"向服务端要几个核",
    # 而真正干活的是服务端的线程池 —— 所以这里固定要 1 个核, 否则会因
    # "Requested N cores but only M total available" 直接失败。
    nprocs = 1 if server else cfg.orca.nprocs

    # Write ORCA input
    inp = build_orca_input(
        xyz_copy,
        base_name=name,
        job=job,
        solvent=solvent,
        nprocs=nprocs,
        maxcore=cfg.orca.maxcore,
        oet_script=Path(cfg.paths.oet_bin) / script,
        cachedir=cfg.paths.get("model_cache"),
        offline=True,
        server=server,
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
