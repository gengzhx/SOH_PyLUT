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


def compute_battery_dynamics_metrics(
    cycles: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | None]:
    """计算单块电池轨迹的单调性违规率、末点偏差及绝对末点偏差。"""
    order = np.argsort(cycles, kind="mergesort")
    sorted_true = np.asarray(y_true, dtype=np.float64)[order]
    sorted_pred = np.asarray(y_pred, dtype=np.float64)[order]
    if len(sorted_pred) == 0:
        return {
            "monotonicity_violation_rate": None,
            "eol_bias": None,
            "abs_eol_bias": None,
        }
    mono_rate = (
        float(np.mean(sorted_pred[1:] > sorted_pred[:-1]))
        if len(sorted_pred) >= 2
        else None
    )
    eol_bias = float(sorted_pred[-1] - sorted_true[-1])
    return {
        "monotonicity_violation_rate": mono_rate,
        "eol_bias": eol_bias,
        "abs_eol_bias": float(abs(eol_bias)),
    }


def summarize_trajectories_by_battery(
    trajectories: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    """按电池汇总回归指标、拐点误差及退化动力学指标，回归沿用 in_regression 口径。"""
    rows = []
    for battery in np.unique(trajectories["battery_index"]):
        mask = trajectories["battery_index"] == battery
        regression_mask = mask & trajectories["in_regression"]
        cycles = trajectories["cycle_index"][mask]
        y_true = trajectories["y_true"][mask]
        y_pred = trajectories["y_pred"][mask]
        rows.append({
            "battery_index": int(battery),
            **compute_regression_metrics(
                trajectories["y_true"][regression_mask],
                trajectories["y_pred"][regression_mask],
            ),
            "trajectory_count": int(mask.sum()),
            **compute_battery_knee_error_percent(cycles, y_true, y_pred),
            **compute_battery_dynamics_metrics(cycles, y_true, y_pred),
        })
    return rows


def summarize_trajectory_dynamics(
    per_battery: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """将逐电池拐点与动力学指标按电池等权平均汇总为模型级指标。"""
    eligible = [
        row["knee_error_percent"]
        for row in per_battery
        if row.get("knee_error_percent") is not None
    ]
    mono_vals = [
        row["monotonicity_violation_rate"]
        for row in per_battery
        if row.get("monotonicity_violation_rate") is not None
    ]
    eol_vals = [
        row["eol_bias"]
        for row in per_battery
        if row.get("eol_bias") is not None
    ]
    abs_eol_vals = [
        row["abs_eol_bias"]
        for row in per_battery
        if row.get("abs_eol_bias") is not None
    ]
    return {
        "knee_error_percent": float(np.mean(eligible)) if eligible else None,
        "monotonicity_violation_rate": float(np.mean(mono_vals)) if mono_vals else None,
        "eol_bias_mean": float(np.mean(eol_vals)) if eol_vals else None,
        "mean_absolute_eol_bias": float(np.mean(abs_eol_vals)) if abs_eol_vals else None,
        "battery_count": len(per_battery),
        "knee_eligible_count": len(eligible),
        "true_knee_missing_count": sum(row["knee_status"] == "true_missing" for row in per_battery),
        "pred_knee_missing_count": sum(row["knee_status"] == "pred_missing" for row in per_battery),
    }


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
