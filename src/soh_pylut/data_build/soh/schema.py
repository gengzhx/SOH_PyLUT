"""SOH 构建阶段的数据结构与特征顺序。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


FEATURE_COLUMNS = (
    "voltage mean",
    "voltage std",
    "voltage kurtosis",
    "voltage skewness",
    "CC Q",
    "CC charge time",
    "voltage slope",
    "voltage entropy",
    "current mean",
    "current std",
    "current kurtosis",
    "current skewness",
    "CV Q",
    "CV charge time",
    "current slope",
    "current entropy",
)

INPUT_COLUMNS = (*FEATURE_COLUMNS, "cycle index")
OUTLIER_COLUMNS = (*FEATURE_COLUMNS, "capacity")


@dataclass
class BatteryData:
    """一条已完成清洗和转换的电池轨迹。"""
    battery_id: str
    x: np.ndarray             # [T, 17]，归一化后的 float32
    y: np.ndarray             # [T, 1]，SOH float32
    cycle_index: np.ndarray   # [T]，清洗前生成、清洗后保留的 int64


@dataclass
class SOHDataset:
    """一次构建所选数据集；电池顺序即文件拼接顺序。"""

    dataset: str
    batteries: list[BatteryData]


@dataclass
class SOHSplit:
    """整块电池所属的角色；members 是该角色在 pairs 表中的行位置。"""

    dataset: SOHDataset
    members: np.ndarray
    battery_ids: tuple[str, ...]
    random_state: int
    ratios: dict[str, float]
