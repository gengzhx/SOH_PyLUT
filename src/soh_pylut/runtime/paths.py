from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from soh_pylut.utils.io import read_yaml, write_yaml


RUNS_ROOT = Path("runs")
DATA_ROOT = Path("data") / "processed"


def resolve_path(base: Path, value: str | Path) -> Path:
    """以 base 为相对路径基准，返回解析后的绝对路径。"""
    return (base / Path(value)).resolve()