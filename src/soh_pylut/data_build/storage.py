"""SOH 数据版本的保存与只读加载。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from soh_pylut.utils.io import read_yaml

from .schema import BatteryData, SOHSplit


def _build_pair_arrays(batteries: tuple[BatteryData, ...]) -> dict[str, np.ndarray]:
    """为单个角色内的电池构造相邻循环对，不在电池边界拼接。"""
    if not batteries:
        return {
            "x1": np.empty((0, 17), dtype=np.float32),
            "x2": np.empty((0, 17), dtype=np.float32),
            "y1": np.empty((0, 1), dtype=np.float32),
            "y2": np.empty((0, 1), dtype=np.float32),
            "cycle_index1": np.empty(0, dtype=np.int64),
            "cycle_index2": np.empty(0, dtype=np.int64),
            "battery_index": np.empty(0, dtype=np.int64),
        }

    return {
        "x1": np.concatenate([b.x[:-1] for b in batteries]),
        "x2": np.concatenate([b.x[1:] for b in batteries]),
        "y1": np.concatenate([b.y[:-1] for b in batteries]),
        "y2": np.concatenate([b.y[1:] for b in batteries]),
        "cycle_index1": np.concatenate([b.cycle_index[:-1] for b in batteries]),
        "cycle_index2": np.concatenate([b.cycle_index[1:] for b in batteries]),
        "battery_index": np.concatenate(
            [
                np.full(max(len(b.x) - 1, 0), index, dtype=np.int64)
                for index, b in enumerate(batteries)
            ]
        ),
    }


def write_soh_dataset(
    splits: dict[str, SOHSplit],
    output_root: Path,
) -> dict[str, Any]:
    """保存三个角色的 pair 数组。"""
    split_counts: dict[str, int] = {}
    for role, split in splits.items():
        directory = output_root / role
        directory.mkdir()
        pair_arrays = _build_pair_arrays(split.batteries)
        np.savez_compressed(
            directory / f"{role}.npz",
            x1=pair_arrays["x1"],
            x2=pair_arrays["x2"],
            y1=pair_arrays["y1"],
            y2=pair_arrays["y2"],
            cycle_index1=pair_arrays["cycle_index1"],
            cycle_index2=pair_arrays["cycle_index2"],
            battery_index=pair_arrays["battery_index"],
            allow_pickle=False,
        )
        split_counts[role] = int(len(pair_arrays["x1"]))

    return {
        "schema_version": "soh-dataset-v3",
        "split_counts": split_counts,
    }

def read_soh_dataset(output_root: Path) -> dict[str, Any]:
    """读回已物化的三个角色及元数据，不重新读取或处理原始 CSV。"""
    root = Path(output_root)
    split_payload = {}

    for role in ("train", "val", "test"):
        with np.load(root / role / f"{role}.npz", allow_pickle=False) as archive:
            split_payload[role] = {
                key: archive[key] for key in archive.files
            }

    return {
        "split": split_payload,
        "statistics": read_yaml(root / "statistics.yaml"),
        "manifest": read_yaml(root / "dataset.yaml"),
        "dataset_root": root,
    }


def read_soh_split(
    output_root: Path, role: str, fields: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """读取明确的单个角色/字段，供零训练转换使用，不触及其他 split 或重做预处理。"""
    with np.load(output_root / role / f"{role}.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in (archive.files if fields is None else fields)}
