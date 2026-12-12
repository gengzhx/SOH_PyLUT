"""后校准资产的统一回归、逐电池拐点、数值诊断、表示成本与多 seed 汇总评价。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from soh_pylut.compression.artifacts import load_model_asset
from soh_pylut.compression.cost import representation_cost
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.utils.io import write_csv, write_yaml

from .compression import evaluate_solution
from .evaluator import merge_trajectory_parts
from .trajectory import (
    aggregate_seed_metrics,
    summarize_trajectories_by_battery,
    summarize_trajectory_dynamics,
)


METRICS = (
    "mae",
    "mape",
    "mse",
    "rmse",
    "knee_error_percent",
    "monotonicity_violation_rate",
    "eol_bias_mean",
    "mean_absolute_eol_bias",
)
IDENTITY_FIELDS = (
    "id",
    "stage",
    "source_tag",
    "group",
    "method",
    "retention",
    "resolution",
    "bitwidth",
    "train_battery_count",
    "label_fraction",
    "physics_scale",
    "shuffle_physics",
    "physics_condition",
    "seed",
)


def infer_physics_condition(item: Mapping[str, Any]) -> str:
    """根据方法与物理配置推断清晰的物理条件标签，避免不同负对照分组碰撞。"""
    explicit = item.get("physics_condition")
    if explicit:
        return str(explicit)
    method = str(item.get("method") or "")
    if method in ("data_only", "none", "float_lut"):
        return method
    if method == "data_raw_physics":
        return "raw_physics"
    if bool(item.get("shuffle_physics", False)):
        return "shuffled"
    scale = item.get("physics_scale")
    if scale is not None and abs(float(scale) - 1.0) > 1e-9:
        return f"scale_{float(scale):g}"
    return "normal"


def _group_key(item: Mapping[str, Any]) -> str:
    return (
        f"{item.get('stage', 'postcalibration')}/{item['source_tag']}/{item['method']}"
        f"/B{item.get('train_battery_count')}/L{item.get('label_fraction')}/P{infer_physics_condition(item)}"
    )


def _summarize_telemetry(diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    rows = diagnostics.get("telemetry") or []
    total_lookups = sum(row["lookup_count"] for row in rows)
    total_clamps = sum(row["clamp_count"] for row in rows)
    oracle = diagnostics.get("integer_oracle") or {}
    return {
        "clamp_fraction": (total_clamps / total_lookups) if total_lookups else None,
        "code_saturation_count": sum(row["code_saturation_count"] for row in rows) if rows else None,
        "accumulator_overflow_count": sum(row["accumulator_overflow_count"] for row in rows) if rows else None,
        "oracle_max_abs_diff": oracle.get("maximum_absolute_difference"),
    }


def evaluate_postcalibration_assets(
    models: Sequence[Mapping[str, Any]],
    dataset_root: Path,
    output_dir: Path,
    *,
    splits: Sequence[str] = ("val",),
    device: str = "cpu",
    batch_size: int = 512,
    oracle_samples: int = 64,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """统一加载单文件 asset.pt，在指定 split 上计算回归、拐点、诊断、成本与配对增益。"""
    outputs: dict[str, Any] = {}
    for split in splits:
        raw = read_soh_split(dataset_root, split)
        arrays = {key: value[:max_pairs] for key, value in raw.items()}
        x1 = torch.from_numpy(arrays["x1"])
        y1 = torch.from_numpy(arrays["y1"])
        x2 = arrays["x2"]

        destination = output_dir / split
        runs: list[dict[str, Any]] = []
        batteries: list[dict[str, Any]] = []

        for item in models:
            model = load_model_asset(item["asset"], device=device)
            model.eval()
            predicted, diagnostics = evaluate_solution(
                model.solution_u, x1, y1, batch_size=batch_size, oracle_samples=oracle_samples,
            )

            next_preds = []
            with torch.no_grad():
                for start in range(0, len(x2), batch_size):
                    batch_x2 = torch.from_numpy(x2[start : start + batch_size]).to(device)
                    next_preds.append(model.solution_u(batch_x2).cpu())

            count = len(predicted)
            trajectories = merge_trajectory_parts([{
                "battery_index": np.tile(arrays["battery_index"], 2),
                "cycle_index": np.concatenate((arrays["cycle_index1"], arrays["cycle_index2"])),
                "y_true": np.concatenate((arrays["y1"], arrays["y2"])).reshape(-1),
                "y_pred": np.concatenate((predicted.numpy(), torch.cat(next_preds).numpy())).reshape(-1),
                "in_regression": np.concatenate((np.ones(count, dtype=bool), np.zeros(count, dtype=bool))),
            }])
            per_battery = summarize_trajectories_by_battery(trajectories)
            dynamics = summarize_trajectory_dynamics(per_battery)

            cost = (
                representation_cost(model.solution_u)
                if isinstance(model.solution_u, (CompactKAN, LUTKAN))
                else {}
            )
            group = item.get("group") or _group_key(item)
            identity = {
                **{key: item.get(key) for key in IDENTITY_FIELDS},
                "physics_condition": infer_physics_condition(item),
                "group": group,
                "split": split,
            }

            batteries.extend({**identity, **row} for row in per_battery)
            runs.append({
                **identity,
                **diagnostics["metrics"],
                **dynamics,
                **_summarize_telemetry(diagnostics),
                "active_edge_count": cost.get("active_edge_count"),
                "table_entries": cost.get("table_entries"),
                "deployment_tensor_bytes": cost.get("deployment_tensor_bytes"),
                "parameter_count": sum(p.numel() for p in model.solution_u.parameters()),
                "asset": str(item["asset"]),
                "run_dir": item.get("run_dir"),
                "checkpoint": item.get("checkpoint"),
            })

        write_csv(destination / "runs.csv", runs)
        write_csv(destination / "per_battery_metrics.csv", batteries)

        baseline = {row["source_tag"]: row for row in runs if row["method"] == "none"}
        comparisons: list[dict[str, Any]] = []
        for row in runs:
            if row["method"] in ("none", "float_lut"):
                continue
            ref = baseline.get(row["source_tag"])
            if ref is None:
                continue
            comparisons.append({
                **{key: row[key] for key in IDENTITY_FIELDS},
                "split": split,
                "reference_id": ref["id"],
                **{
                    f"{metric}_delta": (
                        row[metric] - ref[metric]
                        if row[metric] is not None and ref[metric] is not None
                        else None
                    )
                    for metric in METRICS
                },
            })
        if comparisons:
            write_csv(destination / "comparisons.csv", comparisons)

        physics_advantage = build_physics_advantage_rows(runs, split=split)
        if physics_advantage:
            write_csv(destination / "physics_advantage.csv", physics_advantage)

        summaries = aggregate_seed_metrics(runs, group_key="group", metrics=METRICS)
        descriptors = {
            row["group"]: {
                key: row[key]
                for key in IDENTITY_FIELDS
                if key not in ("id", "group", "seed")
            }
            for row in runs
        }
        summaries = [{**descriptors[row["group"]], **row} for row in summaries]
        write_csv(destination / "summary.csv", summaries)

        summary = {
            "schema_version": "soh-postcalibration-evaluation-v2",
            "split": split,
            "model_count": len(runs),
            "group_count": len(summaries),
            "runs_csv": str(destination / "runs.csv"),
            "summary_csv": str(destination / "summary.csv"),
            "per_battery_csv": str(destination / "per_battery_metrics.csv"),
            "comparisons_csv": str(destination / "comparisons.csv") if comparisons else None,
            "physics_advantage_csv": (
                str(destination / "physics_advantage.csv") if physics_advantage else None
            ),
            "groups": summaries,
        }
        write_yaml(destination / "summary.yaml", summary)
        outputs[split] = summary
    return outputs


def build_physics_advantage_rows(
    runs: Sequence[Mapping[str, Any]],
    *,
    split: str,
) -> list[dict[str, Any]]:
    """构造物理后校准相对纯数据校准 (data_only) 的配对优势明细表。"""
    data_only_exact: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    data_only_by_battery: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in runs:
        if row.get("method") != "data_only":
            continue
        exact_key = (
            row.get("stage"),
            row.get("source_tag"),
            row.get("train_battery_count"),
            row.get("label_fraction"),
            row.get("seed"),
        )
        data_only_exact[exact_key] = row
        bat_key = (
            row.get("stage"),
            row.get("source_tag"),
            row.get("train_battery_count"),
            row.get("seed"),
        )
        data_only_by_battery.setdefault(bat_key, []).append(row)

    rows: list[dict[str, Any]] = []
    for row in runs:
        method = row.get("method")
        if method in ("data_physics", "data_raw_physics"):
            key = (
                row.get("stage"),
                row.get("source_tag"),
                row.get("train_battery_count"),
                row.get("label_fraction"),
                row.get("seed"),
            )
            ref = data_only_exact.get(key)
            refs = [ref] if ref is not None else []
        elif method == "physics_only":
            bat_key = (
                row.get("stage"),
                row.get("source_tag"),
                row.get("train_battery_count"),
                row.get("seed"),
            )
            refs = data_only_by_battery.get(bat_key, [])
        else:
            continue

        for ref in refs:
            rows.append({
                **{key: row[key] for key in IDENTITY_FIELDS},
                "split": split,
                "reference_id": ref["id"],
                "reference_method": ref["method"],
                "reference_label_fraction": ref.get("label_fraction"),
                **{
                    f"{metric}_delta": (
                        row[metric] - ref[metric]
                        if row[metric] is not None and ref[metric] is not None
                        else None
                    )
                    for metric in METRICS
                },
            })
    return rows
