"""冻结基线模型的逐电池评价、跨 seed 统计与显式数据导出。"""

from collections.abc import Mapping, Sequence
import csv
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from soh_pylut.evaluation.baselines import evaluate_checkpoint
from soh_pylut.evaluation.knee import compute_battery_knee_error_percent
from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.tasks.metrics import SOHRegressionMetric
from soh_pylut.utils.io import file_hashe, read_yaml, write_yaml


REGRESSION_METRICS = ("mae", "mape", "mse", "rmse", "count")


def _regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    values = {}
    for name in REGRESSION_METRICS:
        metric = SOHRegressionMetric(name)
        metric.update(torch.from_numpy(prediction), torch.from_numpy(target))
        values[name] = float(metric.compute())
    return values


def aggregate_baseline_runs(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """按模型汇总独立训练 seed；不把电池、搜索 trial 或重试当成 seed。"""
    models = []
    for model in dict.fromkeys(row["model"] for row in rows):
        members = [row for row in rows if row["model"] == model]
        summary = {
            "model": model,
            "seeds": [row["seed"] for row in members],
            "n_seeds": len(members),
        }
        for name in (*REGRESSION_METRICS[:-1], "knee_error_percent"):
            values = [row[name] for row in members if row[name] is not None]
            summary[f"{name}_mean"] = float(np.mean(values)) if values else None
            summary[f"{name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            summary[f"{name}_n_seeds"] = len(values)
        models.append(summary)

    winners = {}
    for metric in ("rmse", "knee_error_percent"):
        # 有 seed 无可评价拐点时不通过缩小 seed 集合生成排名。
        comparable = [
            model for model in models
            if model[f"{metric}_n_seeds"] == model["n_seeds"]
        ]
        if len(comparable) != len(models) or not comparable:
            winners[metric] = None
        else:
            best = min(model[f"{metric}_mean"] for model in comparable)
            winners[metric] = [
                model["model"] for model in comparable if model[f"{metric}_mean"] == best
            ]
    return {
        "models": models,
        "claim": {
            "scope": "observed_mean_over_configured_seeds_not_significance",
            "rmse_winners": winners["rmse"],
            "knee_error_percent_winners": winners["knee_error_percent"],
            "pikan_best_both": (
                None if any(value is None for value in winners.values())
                else all("pikan" in value for value in winners.values())
            ),
        },
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns=None) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_baseline_comparison(
    frozen: Mapping[str, Any],
    output_dir: Path,
    *,
    stage: Literal["val", "test"],
    context: RepositoryContext,
) -> dict[str, Any]:
    """评价显式冻结的候选，输出完整轨迹、逐电池及逐 seed 指标，不执行选参。

    回归指标沿用 x1/y1 口径，拐点使用去重后的完整双端点轨迹。
    无真实拐点的电池不进入拐点均值；预测缺失按既有算法罚 100%。
    """
    output_dir.mkdir(parents=True, exist_ok=False)
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir()
    run_rows, battery_rows = [], []
    for candidate in frozen["candidates"]:
        config_path = context.root / candidate["config_path"]
        checkpoint = context.root / candidate["checkpoint"]
        # 冻结后不能悄悄换权重、配置或数据；这是正式评价的完整性边界。
        if (
            file_hashe(config_path) != candidate["config_sha256"]
            or file_hashe(checkpoint) != candidate["checkpoint_sha256"]
        ):
            raise ValueError("冻结后的训练配置或 checkpoint 已改变")
        cfg = read_yaml(config_path)
        dataset_root = context.root / cfg["data"]["dataset_root"]
        dataset_manifest = read_yaml(dataset_root / "dataset.yaml")
        if file_hashe(dataset_root / "dataset.yaml") != candidate["dataset_manifest_sha256"]:
            raise ValueError("冻结后的数据清单已改变")
        relative_split = f"{stage}/{stage}.npz"
        if file_hashe(dataset_root / relative_split) != dataset_manifest["content_sha256"][relative_split]:
            raise ValueError("评价 split 与已构建数据清单不一致")
        evaluation = evaluate_checkpoint(
            cfg, checkpoint, stage=stage, full_split=True,
            collect_trajectories=True, context=context,
        )
        identity = {"model": candidate["model"], "seed": candidate["seed"], "stage": stage}
        trajectories = evaluation["trajectories"]
        current_batteries = []
        for battery in np.unique(trajectories["battery_index"]):
            mask = trajectories["battery_index"] == battery
            regression_mask = mask & trajectories["in_regression"]
            row = {
                **identity, "battery_index": int(battery),
                **_regression_metrics(
                    trajectories["y_true"][regression_mask],
                    trajectories["y_pred"][regression_mask],
                ),
                "trajectory_count": int(mask.sum()),
                **compute_battery_knee_error_percent(
                    trajectories["cycle_index"][mask],
                    trajectories["y_true"][mask],
                    trajectories["y_pred"][mask],
                ),
            }
            current_batteries.append(row)
        battery_rows.extend(current_batteries)
        knee_values = [
            row["knee_error_percent"] for row in current_batteries
            if row["knee_error_percent"] is not None
        ]
        prediction_path = prediction_dir / f"{candidate['model']}_seed_{candidate['seed']}.csv"
        with prediction_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow((*identity, *trajectories))
            for values in zip(*trajectories.values()):
                writer.writerow((*identity.values(), *(value.item() for value in values)))
        run_rows.append({
            **identity,
            **{
                name: evaluation["metrics"][f"{stage}/y/{name}"]
                for name in REGRESSION_METRICS
            },
            "knee_error_percent": float(np.mean(knee_values)) if knee_values else None,
            "battery_count": len(current_batteries),
            "knee_eligible_count": len(knee_values),
            "true_knee_missing_count": sum(row["knee_status"] == "true_missing" for row in current_batteries),
            "pred_knee_missing_count": sum(row["knee_status"] == "pred_missing" for row in current_batteries),
            "checkpoint": str(checkpoint),
            "predictions": str(prediction_path),
        })
        # 每完成一个模型就保留结果，后续异常不把未完成评价伪装成成功。
        _write_csv(output_dir / "runs.csv", run_rows)
        _write_csv(output_dir / "per_battery_metrics.csv", battery_rows)
    aggregation = aggregate_baseline_runs(run_rows)
    _write_csv(output_dir / "summary.csv", aggregation["models"])
    summary = {
        "schema_version": "baseline-comparison-v1",
        "stage": stage,
        "primary_metric": "rmse",
        "regression_unit": "soh_fraction",
        "mape_unit": "fraction",
        "knee_error_unit": "percent_of_observed_cycle_span",
        "knee_aggregation": "mean_over_true_knee_eligible_batteries_then_mean_over_seeds",
        "regression_view": "x1_y1",
        "trajectory_view": "deduplicated_pair_endpoints_including_last_x2",
        "runs": run_rows,
        **aggregation,
    }
    write_yaml(output_dir / "summary.yaml", summary)
    return summary
