"""运行器（Runners）与产物写入器（Artifact Writers）使用的文件系统辅助工具。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from datetime import datetime, timezone
import os
import hashlib
from pathlib import Path
import tempfile
from typing import Any

import yaml


def _file_version(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def ensure_dir(path: str | Path) -> Path:
    """创建目录树并将其作为 Path 对象返回。

    Args:
        path: 要创建的目录路径。

    Returns:
        目录的 Path 对象。
    """
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def now_iso() -> str:
    """返回时区感知的 UTC 时间戳（ISO 格式）。

    Returns:
        ISO 格式的时间戳字符串。
    """
    return datetime.now(timezone.utc).isoformat()


def read_yaml(path: str | Path) -> dict[str, Any]:
    """从磁盘读取 YAML 映射。

    Args:
        path: YAML 文件路径。

    Returns:
        解析后的字典。

    Raises:
        TypeError: 如果 YAML 文件内容不是映射（字典）。
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"YAML file {path} did not contain a mapping")
    return payload


def write_yaml(path: str | Path, payload: dict[str, Any]) -> Path:
    """原子写入 YAML 映射，并在此之前创建父目录。

    Args:
        path: 输出 YAML 文件路径.
        payload: 要写入的字典数据。

    Returns:
        输出文件的 Path 对象。
    """
    target = Path(path)
    parent = ensure_dir(target.parent)
    temporary: Path | None = None
    descriptor, temporary_name = tempfile.mkstemp(
        dir=parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        temporary = None
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
    return target


def write_lines(path: str | Path, lines: list[str]) -> Path:
    """将列表中的每个元素作为一行写入文件，并以换行符结尾。

    Args:
        path: 输出文件路径。
        lines: 包含多行内容的字符串列表。

    Returns:
        输出文件的 Path 对象。
    """
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
        handle.write("\n")
    return target


def write_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str] | None = None,
) -> Path:
    """将行映射序列写入 CSV 文件，并在此之前创建父目录。"""
    if columns is None:
        if not rows:
            raise ValueError("columns must be provided when rows is empty")
        fieldnames = list(rows[0])
    else:
        fieldnames = list(columns)
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return target

def file_hashe(path: str | Path) -> str:
    """Read fresh bytes, rejecting observable file changes during hashing.

    No timestamp cache: independent consumers always verify current contents.
    Callers must keep inputs stable while using them; this is not a file lock.
    """
    target = Path(path).resolve(strict=True)
    before = _file_version(target.stat())
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        opened = _file_version(os.fstat(handle.fileno()))
        if opened != before:
            raise ValueError(f"file changed during integrity validation: {target}")
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        after = _file_version(os.fstat(handle.fileno()))
    if after != before or _file_version(target.stat()) != before:
        raise ValueError(f"file changed during integrity validation: {target}")
    return digest.hexdigest()

def file_hashes(directory: Path) -> dict[str, str]:
    """计算普通产物文件摘要；清单不包含自身摘要。"""
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(
                f"数据集产物不能是符号链接: {path}"
            )
        if path.is_dir() or path == directory / "dataset.yaml":
            continue
        if not path.is_file():
            raise ValueError(
                f"数据集产物必须是普通文件: {path}"
            )

        with path.open("rb") as handle:
            digest = hashlib.file_digest(
                handle, "sha256"
            ).hexdigest()
        hashes[path.relative_to(directory).as_posix()] = digest

    return hashes