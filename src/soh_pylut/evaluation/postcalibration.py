"""冻结后校准资产的完整回归、逐电池拐点、数值诊断及配对变化。"""

from pathlib import Path
from typing import Any

import numpy as np
import torch

from soh_pylut.compression.artifacts import load_model_asset
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.utils.io import file_hashe, read_yaml, write_csv, write_yaml

from .compression import evaluate_solution
from .evaluator import merge_trajectory_parts
from .trajectory import aggregate_seed_metrics, summarize_trajectories_by_battery


METRICS = ("mae", "mape", "mse", "rmse", "knee_error_percent")
IDENTITY_FIELDS = (
    "id", "source_id", "group", "seed", "method", "profile",
    "label_unit", "label_fraction", "retention", "resolution", "bitwidth",
    "train_battery_count", "train_battery_indices", "battery_selection_seed", "physics_scope",
)


def evaluate_calibration_assets(
    frozen: dict[str, Any], dataset_root: Path, output_dir: Path, *,
    splits: list[str], device: str, batch_size: int, oracle_samples: int,
) -> dict[str, Any]:
    """评价完整指定角色，真实标签仅在此冻结后路径中供最终评价使用。

    x1/y1 回归与基础模型一致；拐点用完整双端点轨迹。缺失拐点沿用已有
    true_missing=null、pred_missing=100% 协议，不按预测成功情况缩小样本。
    """
    outputs = {}
    for split in splits:
        expected = frozen["evaluation_npz_sha256"][split]
        if file_hashe(dataset_root / split / f"{split}.npz") != expected:
            raise ValueError("frozen evaluation data changed")
        arrays = read_soh_split(dataset_root, split)
        if "battery_index" not in arrays:
            raise ValueError("postcalibration knee evaluation requires battery_index; rebuild the dataset")
        destination = output_dir / split
        runs, batteries = [], []
        for member in frozen["members"]:
            if file_hashe(member["manifest"]) != member["manifest_sha256"]:
                raise ValueError("frozen calibration asset manifest changed")
            model, manifest = load_model_asset(member["manifest"], device=device)
            if manifest["weights"]["sha256"] != member["weights_sha256"]:
                raise ValueError("frozen calibration asset weights changed")
            model.eval()
            predicted, diagnostics = evaluate_solution(
                model.solution_u, torch.from_numpy(arrays["x1"]), torch.from_numpy(arrays["y1"]),
                batch_size=batch_size, oracle_samples=oracle_samples,
            )
            next_predictions = []
            with torch.no_grad():
                for start in range(0, len(predicted), batch_size):
                    next_predictions.append(model.solution_u(
                        torch.from_numpy(arrays["x2"][start:start + batch_size]).to(device)
                    ).cpu())
            count = len(predicted)
            trajectories = merge_trajectory_parts([{
                "battery_index": np.tile(arrays["battery_index"], 2),
                "cycle_index": np.concatenate((arrays["cycle_index1"], arrays["cycle_index2"])),
                "y_true": np.concatenate((arrays["y1"], arrays["y2"])).reshape(-1),
                "y_pred": np.concatenate((predicted.numpy(), torch.cat(next_predictions).numpy())).reshape(-1),
                "in_regression": np.concatenate((np.ones(count, dtype=bool), np.zeros(count, dtype=bool))),
            }])
            identity = {key: member[key] for key in IDENTITY_FIELDS}
            identity["split"] = split
            calibration = manifest.get("provenance", {}).get("calibration", {}) if member["method"] != "none" else {}
            views = calibration.get("views", {})
            anchor = calibration.get("physical_anchor", {})
            per_battery = summarize_trajectories_by_battery(trajectories)
            eligible = [row["knee_error_percent"] for row in per_battery if row["knee_error_percent"] is not None]
            prediction_path = destination / "predictions" / f"{member['id']}.csv"
            write_csv(prediction_path, [
                {key: values[index].item() for key, values in trajectories.items()}
                for index in range(len(trajectories["y_true"]))
            ])
            batteries.extend({**identity, **row} for row in per_battery)
            runs.append({
                **identity, **diagnostics["metrics"],
                "knee_error_percent": float(np.mean(eligible)) if eligible else None,
                "battery_count": len(per_battery), "knee_eligible_count": len(eligible),
                "true_knee_missing_count": sum(row["knee_status"] == "true_missing" for row in per_battery),
                "pred_knee_missing_count": sum(row["knee_status"] == "pred_missing" for row in per_battery),
                "deployment_tensor_bytes": manifest["cost"]["deployment_tensor_bytes"],
                "parameter_count": sum(parameter.numel() for parameter in model.solution_u.parameters()),
                "table_entries": manifest["cost"].get("table_entries"),
                "train_unique_label_count": views.get("train", {}).get("unique_label_count", 0),
                "train_data_battery_count": len(views.get("train", {}).get("data_battery_indices", [])),
                "train_physics_battery_count": len(views.get("train", {}).get("physics_battery_indices", [])),
                "val_unique_label_count": views.get("val", {}).get("unique_label_count", 0),
                "anchor_soh": anchor.get("target_soh"), "anchor_weight": anchor.get("weight"),
                "train_anchor_count": views.get("train", {}).get("physical_anchor", {}).get("count", 0),
                "val_anchor_count": views.get("val", {}).get("physical_anchor", {}).get("count", 0),
                "optimizer_updates": calibration.get("optimizer_updates", 0),
                "completed_epochs": calibration.get("completed_epochs", 0),
                "training_wall_seconds": calibration.get("training_wall_seconds", 0.0),
                "manifest": member["manifest"], "predictions": str(prediction_path),
            })
            write_yaml(destination / "diagnostics" / f"{member['id']}.yaml", {
                **identity, "cost": manifest["cost"], **diagnostics,
            })
            write_csv(destination / "runs.csv", runs)
            write_csv(destination / "per_battery_metrics.csv", batteries)
        baseline = {row["source_id"]: row for row in runs if row["method"] == "none"}
        comparisons = []
        for row in runs:
            if row["method"] == "none":
                continue
            reference = baseline[row["source_id"]]
            comparisons.append({
                **{key: row[key] for key in IDENTITY_FIELDS}, "split": split,
                "reference_id": reference["id"],
                **{
                    f"{metric}_delta": (
                        row[metric] - reference[metric]
                        if row[metric] is not None and reference[metric] is not None else None
                    )
                    for metric in METRICS
                },
            })
        if comparisons:
            write_csv(destination / "comparisons.csv", comparisons)
        summaries = aggregate_seed_metrics(runs, group_key="group")
        descriptors = {
            row["group"]: {
                key: row[key] for key in (*IDENTITY_FIELDS, "anchor_soh", "anchor_weight")
                if key not in ("id", "group", "seed")
            }
            for row in runs
        }
        summaries = [{**descriptors[row["group"]], **row} for row in summaries]
        write_csv(destination / "summary.csv", summaries)
        summary = {
            "schema_version": "soh-postcalibration-evaluation-v1",
            "split": split, "regression_view": "x1_y1",
            "regression_unit": "soh_fraction", "mape_unit": "fraction",
            "knee_error_unit": "percent_of_observed_cycle_span",
            "trajectory_view": "deduplicated_pair_endpoints_including_last_x2",
            "knee_aggregation": "battery_equal_within_seed_then_seed_equal",
            "delta_convention": "calibrated_minus_uncalibrated",
            "seed_scope": "calibration_randomness_for_each_explicit_source_and_battery_selection",
            "runs": runs, "groups": summaries,
        }
        write_yaml(destination / "summary.yaml", summary)
        outputs[split] = summary
    return outputs
