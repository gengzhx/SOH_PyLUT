from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from soh_pylut.utils.io import read_yaml, write_yaml


RUNS_ROOT = Path("runs")
DATA_ROOT = Path("data") / "processed"

def resolve_under_root(
    root: Path,
    value: str | Path,
    *,
    allowed_root: Path,
    field: str,
    allow_root: bool = False,
    allow_absolute: bool = False,
) -> Path:
    """将一个相对配置路径解析为 allowed_root 的后代，拒绝任何逃逸。"""
    raw = Path(value)
    if raw.is_absolute() and not allow_absolute:
        raise ValueError(f"{field} must be a repository-root-relative path")
    if not raw.is_absolute() and ".." in raw.parts:
        raise ValueError(f"{field} must be a relative path inside {allowed_root.as_posix()}")
    target = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    allowed = (root / allowed_root).resolve()
    if (target != allowed or not allow_root) and allowed not in target.parents:
        raise ValueError(f"{field} must be a descendant of {allowed_root.as_posix()}")
    return target

