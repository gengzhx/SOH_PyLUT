"""四个数据源共用的 PIKAN CSV 清洗与转换。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import BatteryData, FEATURE_COLUMNS, OUTLIER_COLUMNS


def process_csv(
    path: Path,
    *,
    source_root: Path,
    source: str,
    nominal_capacity_ah: float,
) -> BatteryData:
    """将一个特征 CSV 转换为规范轨迹。

    输入为 16 个健康特征及 capacity；输出包含归一化输入、SOH、
    原始行序循环坐标、归一化参数和清洗记录。
    """
    relative = path.relative_to(source_root)

    frame = pd.read_csv(path)
    frame = frame.loc[:, [*FEATURE_COLUMNS, "capacity"]].copy()

    # 必须在清洗前插入；reset_index 不改变这列的值。
    frame.insert(
        len(frame.columns) - 1,
        "cycle index",
        np.arange(len(frame), dtype=np.int64),
    )

    replaced = frame.replace([np.inf, -np.inf], np.nan)
    finite_mask = ~replaced.isna().any(axis=1)

    finite = replaced.loc[finite_mask].reset_index(drop=True)

    # 循环坐标不是测量值，不能因其时间位置而删除合法记录。
    measurements = finite.loc[:, list(OUTLIER_COLUMNS)]
    mean = measurements.mean()
    std = measurements.std(ddof=1)

    column_outliers = (
        measurements.lt(mean - 3.0 * std)
        | measurements.gt(mean + 3.0 * std)
    )
    outlier_mask = column_outliers.any(axis=1)

    cleaned = finite.loc[~outlier_mask].reset_index(drop=True)

    features = cleaned.iloc[:, :-1].to_numpy(dtype=np.float64)
    minimum = features.min(axis=0)
    maximum = features.max(axis=0)

    # 不使用 epsilon、替代 scale 或额外 clip。
    # 零极差直接报错，不生成伪造的归一化结果。
    with np.errstate(divide="raise", invalid="raise"):
        normalized = (
            2.0 * (features - minimum)
            / (maximum - minimum)
            - 1.0
        )

    soh = (
        cleaned["capacity"].to_numpy(dtype=np.float64)
        / float(nominal_capacity_ah)
    )

    return BatteryData(
        battery_id=f"{source}:{relative.with_suffix('').as_posix()}",
        x=normalized.astype(np.float32),
        y=soh.astype(np.float32).reshape(-1, 1),
        cycle_index=cleaned["cycle index"].to_numpy(dtype=np.int64)
    )
