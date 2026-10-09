"""Configuration loading for the UMA workflow.

config.yaml 里的路径支持环境变量展开与相对路径:
    ${VAR}              环境变量 (未设置则为空)
    ${VAR:-default}     环境变量, 未设置时用 default
    ./xxx  或  xxx      相对本目录 (orca-uma/) 解析
所以整套可以直接换机器用, 靠环境变量 (ORCA_BIN / MLP_ENV / UMA_MODEL / XTB_BIN ...)
覆盖, 不必改文件。可用 ORCA_UMA_CONFIG 指定另一份 config.yaml。
"""
from __future__ import annotations   # 兼容 Python 3.9 (注解延迟求值)

import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]        # orca-uma/
CONFIG_DIR = ROOT / "config"
DEFAULT_CONFIG = CONFIG_DIR / "config.yaml"

# 允许默认值里再套一层 ${...} (如 ${OET_PYTHON:-${MLP_ENV:-../envs/x}/bin/python3})
_ENV_RE = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-((?:[^{}]|\{[^{}]*\})*))?\}')


def _expand_env(value: str, _depth: int = 0) -> str:
    """展开 ${VAR} / ${VAR:-default}; 支持嵌套, 反复展开直到稳定。"""
    if _depth > 5 or '${' not in value:
        return value

    def repl(m):
        var, default = m.group(1), m.group(2)
        env = os.environ.get(var)
        if env:
            return env
        return default if default is not None else ''

    new = _ENV_RE.sub(repl, value)
    return _expand_env(new, _depth + 1) if new != value else new


def _resolve(value):
    """递归展开环境变量; paths 段里的相对路径按本目录解析。"""
    if isinstance(value, str):
        return _expand_env(value)
    if isinstance(value, dict):
        return {k: _resolve(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v) for v in value]
    return value


def _abs(val: str) -> str:
    """相对本目录的路径解析成绝对路径; 纯命令名 (如 'xtb') 保持原样交给 PATH。"""
    if isinstance(val, str) and val and not os.path.isabs(val) \
            and (os.path.sep in val or val.startswith('.')):
        return str((ROOT / val).resolve())
    return val


def _resolve_paths(data: dict) -> dict:
    paths = data.get('paths') or {}
    for key, val in list(paths.items()):
        paths[key] = _abs(val)
    jobs = data.get('jobs') or {}
    if 'base_dir' in jobs:
        jobs['base_dir'] = _abs(jobs['base_dir'])
    return data


class Config:
    """Central configuration object loaded from config/config.yaml."""

    def __init__(self, path: Path | str = DEFAULT_CONFIG):
        with open(path) as f:
            self._data = _resolve_paths(_resolve(yaml.safe_load(f)))

    def __getattr__(self, name: str):
        if name in self._data:
            value = self._data[name]
            if isinstance(value, dict):
                return _Section(value)
            return value
        raise AttributeError(f"Config has no section '{name}'")

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config({self._data})"


class _Section:
    """Attribute-style access for nested config sections."""

    def __init__(self, data: dict):
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name: str):
        if name in self._data:
            return self._data[name]
        raise AttributeError(f"Section has no key '{name}'")

    def get(self, name: str, default=None):
        return self._data.get(name, default)

    def __repr__(self) -> str:  # pragma: no cover
        return repr(self._data)


def load_config(path: Path | str | None = None) -> Config:
    """Load the workflow configuration (可用 ORCA_UMA_CONFIG 覆盖 config 路径)。"""
    return Config(path or os.environ.get('ORCA_UMA_CONFIG') or DEFAULT_CONFIG)
