"""后校准视图构建：电池选择、按 pair 比例抽样与物理锚点提取。"""

from collections.abc import Mapping
from functools import lru_cache
import hashlib
import math
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from soh_pylut.data_build.storage import read_soh_split

SOURCE_FIELDS = ("x1", "x2", "y1", "y2", "cycle_index1", "cycle_index2", "battery_index")
DATA_FIELDS = ("x1", "x2", "y1", "y2")
PHYSICS_FIELDS = ("x1", "x2")


def select_training_batteries(
    battery_index: np.ndarray, *, count: int | None = None, seed: int = 0,
) -> np.ndarray:
    """按固定哈希排名选择前 count 块电池；count=None 表示使用全部。"""
    available = np.unique(battery_index)
    if count is None:
        return np.ones(len(battery_index), dtype=bool)
    if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= len(available):
        raise ValueError(f"train_battery_count must be an integer in [1, {len(available)}]")
    ranked = sorted(available.tolist(), key=lambda idx: (
        hashlib.sha256(f"{seed}\0train-battery\0{idx}".encode()).digest(), idx,
    ))
    selected = sorted(ranked[:count])
    return np.isin(battery_index, selected)


@lru_cache(maxsize=64)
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
    idx = np.sort(np.asarray(ranked[:keep_count], dtype=np.int64))
    idx.setflags(write=False)
    return idx


@lru_cache(maxsize=16)
def _cached_soh_split(root_str: str, role: str, mtime_ns: int) -> dict[str, np.ndarray]:
    del mtime_ns
    loaded = read_soh_split(Path(root_str), role, SOURCE_FIELDS)
    for arr in loaded.values():
        arr.setflags(write=False)
    return loaded


def build_physics_anchor_view(arrays: Mapping[str, np.ndarray]) -> dict[str, Tensor]:
    """提取每块电池 cycle_index1 最早的 x1 作为 SOH 先验锚点。"""
    batteries = arrays["battery_index"]
    cycles = arrays["cycle_index1"]
    order = np.lexsort((np.arange(len(batteries)), cycles, batteries))
    _, first = np.unique(batteries[order], return_index=True)
    return {"x1": torch.from_numpy(arrays["x1"][order[first]])}


def within_battery_permutation(
    battery_index: np.ndarray, *, seed: int, role: str,
) -> np.ndarray:
    """生成同电池内的确定性重排索引；电池内样本数 > 1 时保证打破原对应顺序。"""
    perm = np.arange(len(battery_index), dtype=np.int64)
    for battery in np.unique(battery_index):
        positions = np.flatnonzero(battery_index == battery)
        if len(positions) <= 1:
            continue
        digest = hashlib.sha256(
            f"{seed}\0{role}\0physics-shuffle\0{int(battery)}".encode(),
        ).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        shuffled = rng.permutation(positions)
        if np.array_equal(shuffled, positions):
            shuffled = np.roll(positions, 1)
        perm[positions] = shuffled
    return perm


def build_raw_physics_view(
    arrays: Mapping[str, np.ndarray],
    pair_idx: np.ndarray,
    *,
    min_dt: float = 1e-6,
) -> dict[str, Tensor]:
    """从当前可见标签子集按同电芯循环序构造相邻观测点对及归一化循环斜率目标（无 DDMM）。"""
    x = np.concatenate((arrays["x1"][pair_idx], arrays["x2"][pair_idx]), axis=0)
    y = np.concatenate((arrays["y1"][pair_idx], arrays["y2"][pair_idx]), axis=0)
    cyc = np.concatenate((arrays["cycle_index1"][pair_idx], arrays["cycle_index2"][pair_idx]), axis=0)
    bat = np.concatenate((arrays["battery_index"][pair_idx], arrays["battery_index"][pair_idx]), axis=0)

    order = np.lexsort((cyc, bat))
    bat_s = bat[order]
    cyc_s = cyc[order]
    keep = np.ones(len(order), dtype=bool)
    if len(order) > 1:
        keep[1:] = (bat_s[1:] != bat_s[:-1]) | (cyc_s[1:] != cyc_s[:-1])
    uniq = order[keep]

    bat_u = bat[uniq]
    x_u = x[uniq]
    y_u = y[uniq]
    same_bat = bat_u[1:] == bat_u[:-1]
    x1 = x_u[:-1][same_bat]
    x2 = x_u[1:][same_bat]
    y1 = y_u[:-1][same_bat]
    y2 = y_u[1:][same_bat]

    dt = (x2[:, -1:] - x1[:, -1:]).astype(np.float32, copy=False)
    valid = dt[:, 0] > min_dt
    x1, x2, y1, y2, dt = x1[valid], x2[valid], y1[valid], y2[valid], dt[valid]
    target_slope = ((y2 - y1) / dt).astype(np.float32, copy=False)
    return {
        "x1": torch.from_numpy(np.ascontiguousarray(x1)),
        "x2": torch.from_numpy(np.ascontiguousarray(x2)),
        "dt": torch.from_numpy(np.ascontiguousarray(dt)),
        "target_slope": torch.from_numpy(np.ascontiguousarray(target_slope)),
    }


def read_calibration_view(
    root: Path,
    role: str,
    *,
    label_fraction: float = 1.0,
    train_battery_count: int | None = None,
    seed: int = 0,
    shuffle_physics: bool = False,
) -> dict[str, dict[str, Tensor]]:
    """统一物化 data / physics / anchor 三个池，仅保留模型消费的张量列。"""
    if role not in ("train", "val"):
        raise ValueError("calibration views only read train/val")

    split_path = Path(root) / role / f"{role}.npz"
    source = _cached_soh_split(str(Path(root).resolve()), role, split_path.stat().st_mtime_ns)
    selection_mask = select_training_batteries(
        source["battery_index"],
        count=train_battery_count if role == "train" else None,
        seed=seed,
    )
    if selection_mask.all():
        arrays = {key: np.array(value, copy=True) for key, value in source.items()}
    else:
        arrays = {key: value[selection_mask] for key, value in source.items()}

    pools: dict[str, dict[str, Tensor]] = {
        "physics": {key: torch.from_numpy(arrays[key]) for key in PHYSICS_FIELDS},
        "anchor": build_physics_anchor_view(arrays),
    }
    if shuffle_physics:
        perm = within_battery_permutation(arrays["battery_index"], seed=seed, role=role)
        pools["physics"]["x1_target"] = pools["physics"]["x1"][perm]
        pools["physics"]["x2_target"] = pools["physics"]["x2"][perm]

    fraction = label_fraction if role == "train" else 1.0
    if fraction > 0.0:
        pair_idx = sample_pair_indices(len(arrays["x1"]), fraction, seed=seed, role=role)
        pools["data"] = {key: torch.from_numpy(arrays[key][pair_idx]) for key in DATA_FIELDS}
        pools["raw_physics"] = build_raw_physics_view(arrays, pair_idx)

    return pools
