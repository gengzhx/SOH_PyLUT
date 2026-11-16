"""SOH 数据版本的保存与只读加载。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from soh_pylut.utils.io import read_yaml

from .schema import SOHSplit

def write_soh_dataset(
    splits: dict[str, SOHSplit],
    output_root: Path,
) -> dict[str, Any]:
    """保存三个角色的 pair 数组。"""
    batteries = splits["train"].dataset.batteries

    # 每块电池先构造 pair，再拼接；不能在电池连接处生成伪相邻样本。
    pair_arrays = {
        "x1": np.concatenate([battery.x[:-1] for battery in batteries]),
        "x2": np.concatenate([battery.x[1:] for battery in batteries]),
        "y1": np.concatenate([battery.y[:-1] for battery in batteries]),
        "y2": np.concatenate([battery.y[1:] for battery in batteries]),
        "cycle_index1": np.concatenate(
            [battery.cycle_index[:-1] for battery in batteries]
        ),
        "cycle_index2": np.concatenate(
            [battery.cycle_index[1:] for battery in batteries]
        ),
        "battery_index": np.concatenate(
            [
                np.full(len(battery.x[:-1]), index, dtype=np.int64)
                for index, battery in enumerate(batteries)
            ]
        ),
    }
    for role, split in splits.items():
        directory = output_root / role
        directory.mkdir()
        np.savez_compressed(
            directory / f"{role}.npz",
            **{
                key: values[split.members]
                for key, values in pair_arrays.items()
            },
        )

    split_counts = {
        role: int(len(split.members)) for role, split in splits.items()
    }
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

