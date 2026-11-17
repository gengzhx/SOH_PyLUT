"""基于 R32 连续铰链拟合的逐电池百分比拐点误差离线计算。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def detect_knee(cycles: np.ndarray, soh: np.ndarray) -> dict[str, Any]:
    """用连续铰链线性拟合与 BIC 检验检测加速退化拐点，返回归一化位置 [0, 1]。"""
    tau = np.asarray(cycles, dtype=np.float64).reshape(-1)
    y = np.asarray(soh, dtype=np.float64).reshape(-1)
    if len(tau) < 20 or len(tau) != len(y) or not np.all(np.diff(tau) > 0):
        return {"available": False, "position": None, "reason": "invalid_or_short_trajectory"}

    normalized_tau = (tau - tau[0]) / (tau[-1] - tau[0])
    count = min(256, len(tau))
    grid = np.linspace(0.0, 1.0, count)
    values = np.interp(grid, normalized_tau, y)

    window = max(5, int(round(count * 0.03)))
    window += int(window % 2 == 0)
    if window >= count:
        window = count - 1 if count % 2 == 0 else count
    if window >= 3:
        pad = window // 2
        values = np.convolve(
            np.pad(values, pad, mode="reflect"),
            np.ones(window, dtype=np.float64) / window,
            mode="valid",
        )

    linear = np.column_stack((np.ones(count), grid))
    linear_beta = np.linalg.lstsq(linear, values, rcond=None)[0]
    linear_sse = float(np.sum(np.square(values - linear @ linear_beta)))

    lower = max(5, int(math.ceil(0.1 * count)))
    upper = min(count - 5, int(math.floor(0.9 * count)))
    best: tuple[float, int, np.ndarray] | None = None
    for index in range(lower, upper + 1):
        hinge = np.maximum(grid - grid[index], 0.0)
        design = np.column_stack((np.ones(count), grid, hinge))
        beta = np.linalg.lstsq(design, values, rcond=None)[0]
        if float(beta[2]) >= 0.0:
            continue
        sse = float(np.sum(np.square(values - design @ beta)))
        if best is None or sse < best[0]:
            best = (sse, index, beta)

    if best is None:
        return {"available": False, "position": None, "reason": "no_accelerating_break"}

    segmented_sse, index, beta = best
    bic_linear = count * math.log(max(linear_sse / count, 1e-18)) + 2.0 * math.log(count)
    bic_segmented = count * math.log(max(segmented_sse / count, 1e-18)) + 4.0 * math.log(count)
    bic_gain = bic_linear - bic_segmented
    residual_rmse = math.sqrt(segmented_sse / max(count - 3, 1))
    slope_change = -float(beta[2])
    available = bic_gain >= 10.0 and slope_change >= max(0.002, 3.0 * residual_rmse)

    return {
        "available": available,
        "position": float(grid[index]) if available else None,
        "bic_gain": float(bic_gain),
        "slope_change": slope_change,
        "reason": "detected" if available else "insufficient_break_evidence",
    }


def compute_battery_knee_error_percent(
    cycles: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """计算单块电池的 R32 百分比拐点误差（%）。"""
    order = np.argsort(cycles)
    c = np.asarray(cycles, dtype=np.float64)[order]
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)[order]
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)[order]

    true_knee = detect_knee(c, yt)
    pred_knee = detect_knee(c, yp)

    if not true_knee["available"]:
        knee_error: float | None = None
        status = "true_missing"
    elif not pred_knee["available"]:
        knee_error = 100.0
        status = "pred_missing"
    else:
        knee_error = 100.0 * abs(float(pred_knee["position"]) - float(true_knee["position"]))
        status = "available"

    span = float(c[-1] - c[0]) if len(c) else 0.0
    return {
        "knee_error_percent": knee_error,
        "knee_status": status,
        "true_knee_cycle": None if true_knee["position"] is None else float(c[0] + true_knee["position"] * span),
        "pred_knee_cycle": None if pred_knee["position"] is None else float(c[0] + pred_knee["position"] * span),
    }