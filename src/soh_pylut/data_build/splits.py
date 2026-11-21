"""整块电池隔离的三角色划分及同电池相邻 pair 构造。"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from .schema import SOHDataset, SOHSplit,BatteryData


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
    
    splits = {}
    for role, ids in groups.items():
        id_set = set(ids)
        splits[role] = SOHSplit(
            dataset_name=dataset.dataset,
            batteries=tuple(
                battery for battery in dataset.batteries
                if battery.battery_id in id_set
            ),
            battery_ids=ids,
            random_state=seed,
            ratios=ratios,
        )
    return splits
