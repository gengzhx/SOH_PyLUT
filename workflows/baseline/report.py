"""Baseline 冻结模型的逐电池评价、跨 seed 对比与论文表格导出。"""

from collections.abc import Mapping, Sequence
import csv
from pathlib import Path
from typing import Any, Literal

import numpy as np
from tqdm.auto import tqdm

from soh_pylut.evaluation.evaluator import evaluate_checkpoint
from soh_pylut.evaluation.trajectory import (
    REGRESSION_METRICS,
    aggregate_seed_metrics,
    summarize_trajectories_by_battery,
)
from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml


def aggregate_baseline_runs(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """按模型汇总独立训练 seed，并生成 baseline 对比胜出结论。"""
    models = aggregate_seed_metrics(rows)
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
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    run_rows, battery_rows = [], []
    progress = tqdm(frozen["candidates"], desc=f"Evaluate ({stage})", unit="model")
    for candidate in progress:
        progress.set_postfix_str(f"{candidate['model']}_seed_{candidate['seed']}")
        config_path = context.root / candidate["config_path"]
        checkpoint = context.root / candidate["checkpoint"]
        cfg = read_yaml(config_path)
        evaluation = evaluate_checkpoint(
            cfg, checkpoint, stage=stage, full_split=True,
            collect_trajectories=True, context=context,
        )
        identity = {"model": candidate["model"], "seed": candidate["seed"], "stage": stage}
        trajectories = evaluation["trajectories"]
        current_batteries = [
            {**identity, **row}
            for row in summarize_trajectories_by_battery(trajectories)
        ]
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
        write_csv(output_dir / "runs.csv", run_rows)
        write_csv(output_dir / "per_battery_metrics.csv", battery_rows)
    aggregation = aggregate_baseline_runs(run_rows)
    write_csv(output_dir / "summary.csv", aggregation["models"])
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
