"""后校准视图构建：电池选择、按 pair 比例抽样与物理锚点提取。"""

import hashlib
import math
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from soh_pylut.data_build.storage import read_soh_split

PAIR_FIELDS = ("x1", "x2", "y1", "y2", "cycle_index1", "cycle_index2", "battery_index")
PHYSICS_FIELDS = ("x1", "x2", "cycle_index1", "cycle_index2", "battery_index")


def select_training_batteries(
    battery_index: np.ndarray, *, count: int | None = None, seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """按固定哈希排名选择前 count 块电池；count=None 表示使用全部。"""
    available = np.unique(battery_index)
    if count is None:
        selected = available.tolist()
    else:
        if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= len(available):
            raise ValueError(f"train_battery_count must be an integer in [1, {len(available)}]")
        ranked = sorted(available.tolist(), key=lambda idx: (
            hashlib.sha256(f"{seed}\0train-battery\0{idx}".encode()).digest(), idx,
        ))
        selected = sorted(ranked[:count])
    return np.isin(battery_index, selected), {
        "requested_count": count,
        "selected_battery_count": len(selected),
        "selected_battery_indices": selected,
    }


def sample_pair_indices(count: int, fraction: float, *, seed: int, role: str) -> np.ndarray:
    """按固定哈希排名抽取指定比例的 pair 索引，保证不同比例间嵌套。"""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("label_fraction must be in [0, 1]")
    keep_count = math.ceil(count * fraction)
    if keep_count == 0:
        return np.empty(0, dtype=np.int64)
    if keep_count == count:
        return np.arange(count, dtype=np.int64)
    ranked = sorted(range(count), key=lambda idx: (
        hashlib.sha256(f"{seed}\0{role}\0pair\0{idx}".encode()).digest(), idx,
    ))
    return np.sort(np.asarray(ranked[:keep_count], dtype=np.int64))


def build_physics_anchor_view(physics: dict[str, Tensor]) -> dict[str, Tensor]:
    """从物理池提取每块电池 cycle_index1 最早的 x1 作为 SOH 先验锚点。"""
    batteries = physics["battery_index"].cpu().numpy()
    cycles = physics["cycle_index1"].cpu().numpy()
    order = np.lexsort((np.arange(len(batteries)), cycles, batteries))
    _, first = np.unique(batteries[order], return_index=True)
    indices = torch.from_numpy(order[first])
    return {key: physics[key][indices] for key in ("x1", "battery_index", "cycle_index1")}


def read_calibration_view(
    root: Path,
    role: str,
    *,
    label_fraction: float = 1.0,
    train_battery_count: int | None = None,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Tensor]], dict[str, Any]]:
    """统一物化 data / physics / anchor 三个池，由 Task 按需取用。"""
    if role not in ("train", "val"):
        raise ValueError("calibration views only read train/val")

    source = read_soh_split(root, role, PAIR_FIELDS)
    selection_mask, selection = select_training_batteries(
        source["battery_index"],
        count=train_battery_count if role == "train" else None,
        seed=seed,
    )
    arrays = {key: value[selection_mask] for key, value in source.items()}

    pools: dict[str, dict[str, Tensor]] = {}

    # 1. 物理池：使用选定范围内的全部无标签输入
    pools["physics"] = {key: torch.from_numpy(arrays[key]) for key in PHYSICS_FIELDS}

    # 2. 锚点池：每块电池最早的 x1
    pools["anchor"] = build_physics_anchor_view(pools["physics"])

    # 3. 监督池：val 保留全量用于选模，train 按 label_fraction 抽取 pair
    fraction = label_fraction if role == "train" else 1.0
    if fraction > 0.0:
        pair_idx = sample_pair_indices(len(arrays["x1"]), fraction, seed=seed, role=role)
        pools["data"] = {key: torch.from_numpy(arrays[key][pair_idx]) for key in PAIR_FIELDS}

    manifest = {
        "role": role,
        "label_fraction": fraction,
        "battery_selection": selection,
        "data_pair_count": len(pools["data"]["x1"]) if "data" in pools else 0,
        "physics_pair_count": len(pools["physics"]["x1"]),
        "anchor_count": len(pools["anchor"]["x1"]),
    }
    return pools, manifest