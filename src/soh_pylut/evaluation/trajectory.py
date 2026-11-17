"""逐电池轨迹指标计算与跨 seed 通用统计聚合。"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from soh_pylut.evaluation.knee import compute_battery_knee_error_percent
from soh_pylut.tasks.metrics import SOHRegressionMetric


REGRESSION_METRICS = ("mae", "mape", "mse", "rmse", "count")


def compute_regression_metrics(
    target: np.ndarray, prediction: np.ndarray,
) -> dict[str, float]:
    """计算单组预测与真值数组的回归指标。"""
    values = {}
    for name in REGRESSION_METRICS:
        metric = SOHRegressionMetric(name)
        metric.update(torch.from_numpy(prediction), torch.from_numpy(target))
        values[name] = float(metric.compute())
    return values


def summarize_trajectories_by_battery(
    trajectories: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    """按电池汇总回归指标与拐点误差，回归沿用 in_regression 口径。"""
    rows = []
    for battery in np.unique(trajectories["battery_index"]):
        mask = trajectories["battery_index"] == battery
        regression_mask = mask & trajectories["in_regression"]
        rows.append({
            "battery_index": int(battery),
            **compute_regression_metrics(
                trajectories["y_true"][regression_mask],
                trajectories["y_pred"][regression_mask],
            ),
            "trajectory_count": int(mask.sum()),
            **compute_battery_knee_error_percent(
                trajectories["cycle_index"][mask],
                trajectories["y_true"][mask],
                trajectories["y_pred"][mask],
            ),
        })
    return rows


def aggregate_seed_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_key: str = "model",
    metrics: Sequence[str] = (*REGRESSION_METRICS[:-1], "knee_error_percent"),
) -> list[dict[str, Any]]:
    """按分组键汇总独立训练 seed 的均值、样本标准差与有效 seed 计数。"""
    summaries = []
    for group in dict.fromkeys(row[group_key] for row in rows):
        members = [row for row in rows if row[group_key] == group]
        summary: dict[str, Any] = {
            group_key: group,
            "seeds": [row["seed"] for row in members],
            "n_seeds": len(members),
        }
        for name in metrics:
            values = [row[name] for row in members if row[name] is not None]
            summary[f"{name}_mean"] = float(np.mean(values)) if values else None
            summary[f"{name}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else None
            )
            summary[f"{name}_n_seeds"] = len(values)
        summaries.append(summary)
    return summaries
