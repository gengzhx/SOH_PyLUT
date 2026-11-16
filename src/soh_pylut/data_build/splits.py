"""整块电池隔离的三角色划分及同电池相邻 pair 构造。"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from .schema import SOHDataset, SOHSplit


def create_pair_splits(
    dataset: SOHDataset,
    *,
    ratios: dict[str, float],
    seed: int,
) -> dict[str, SOHSplit]:
    """先分配整块电池的 Train/Val/Test 角色，再构造角色内 pair。

    ratios 针对电池数量，而非 pair 数量。同一个 battery_id 对应的
    所有轨迹和 pair 始终属于同一角色；members 是 pairs 表行位置。
    """
    ratios = {role: float(ratios[role]) for role in ("train", "val", "test")}
    battery_ids = sorted({battery.battery_id for battery in dataset.batteries})
    train_ids, remaining_ids = train_test_split(
        battery_ids,
        train_size=ratios["train"] / sum(ratios.values()),
        random_state=seed,
        shuffle=True,
    )
    val_ids, test_ids = train_test_split(
        remaining_ids,
        test_size=ratios["test"] / (ratios["val"] + ratios["test"]),
        random_state=seed,
        shuffle=True,
    )
    groups = {
        "train": tuple(train_ids),
        "val": tuple(val_ids),
        "test": tuple(test_ids),
    }
    battery_roles = {
        battery_id: role for role, ids in groups.items() for battery_id in ids
    }

    role_slices: dict[str, list[np.ndarray]] = {role: [] for role in groups}
    offset = 0
    for battery in dataset.batteries:
        n_pairs = len(battery.x) - 1
        if n_pairs > 0:
            role = battery_roles[battery.battery_id]
            role_slices[role].append(
                np.arange(offset, offset + n_pairs, dtype=np.int64)
            )
            offset += n_pairs

    # pair 保持文件和循环顺序；随机性只用于电池角色分配。
    members = {
        role: np.concatenate(slices) if slices else np.empty(0, dtype=np.int64)
        for role, slices in role_slices.items()
    }

    return {
        role: SOHSplit(
            dataset=dataset,
            members=indices,
            battery_ids=groups[role],
            random_state=seed,
            ratios=ratios,
        )
        for role, indices in members.items()
    }
