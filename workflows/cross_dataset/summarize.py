"""跨多数据集（HUST / XJTU / MIT / TJU）全阶段汇总脚本。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.evaluation.postcalibration import METRICS
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml
from workflows._common import prepare_workflow_dir, run_workflow_cli


LOWER_IS_BETTER_METRICS = (
    "mae",
    "mape",
    "mse",
    "rmse",
    "knee_error_percent",
    "monotonicity_violation_rate",
    "mean_absolute_eol_bias",
)


def _resolve_eval_split_dir(path_str: str, split: str, repository: RepositoryContext) -> Path:
    base = resolve_path(repository.root, path_str)
    if (base / "runs.csv").is_file():
        return base
    candidate = base / "evaluation" / split
    if (candidate / "runs.csv").is_file():
        return candidate
    raise FileNotFoundError(f"runs.csv not found under {base} or {candidate}")


def _resolve_stage_dir(entry: Mapping[str, Any], key: str, stage_name: str, repository: RepositoryContext) -> str | None:
    if entry.get(key):
        return str(entry[key])
    if entry.get("dataset_run_dir"):
        run_dir = resolve_path(repository.root, entry["dataset_run_dir"])
        state_path = run_dir / "pipeline_state.yaml"
        if state_path.is_file():
            state = read_yaml(state_path)
            stage_info = state.get(stage_name) or {}
            if stage_info.get("output_dir"):
                return str(stage_info["output_dir"])
    return None


def _aggregate_metrics(df: pd.DataFrame, group_cols: list[str], metric_cols: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if df.empty:
        return rows
    for keys, group in df.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = {
            col: (None if pd.isna(val) else val)
            for col, val in zip(group_cols, keys)
        }
        row["n_rows"] = int(len(group))
        for col in metric_cols:
            if col not in group.columns:
                continue
            vals = group[col].dropna().to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(vals)) if len(vals) else None
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            if col.endswith("_delta") and col[:-6] in LOWER_IS_BETTER_METRICS:
                row[f"{col[:-6]}_win_rate"] = float(np.mean(vals < 0.0)) if len(vals) else None
        rows.append(row)
    return rows


def _first_existing_file(candidates: list[Path]) -> Path | None:
    """返回候选路径列表中首个存在的文件路径，不存在则返回 None。"""
    for path in candidates:
        if path.is_file():
            return path
    return None


def _collect_postcalibration_frames(
    stage_dir: str,
    dataset_name: Any,
    split: str,
    repository: RepositoryContext,
    runs_frames: list[pd.DataFrame],
    adv_frames: list[pd.DataFrame],
) -> None:
    """读取后校准阶段指定 split 下的 runs.csv 与 physics_advantage.csv，并追加数据集标签。"""
    eval_dir = _resolve_eval_split_dir(stage_dir, split, repository)
    runs_df = pd.read_csv(eval_dir / "runs.csv")
    runs_df["dataset"] = dataset_name
    runs_frames.append(runs_df)
    adv_path = eval_dir / "physics_advantage.csv"
    if adv_path.is_file():
        adv_df = pd.read_csv(adv_path)
        adv_df["dataset"] = dataset_name
        adv_frames.append(adv_df)


def run_cross_dataset_summary(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """汇总多数据集的基础模型、压缩退化、后校准主网格恢复、电池预算与标签预算优势总表。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)

    split = str(resolved_cfg.get("split", "test"))
    datasets_cfg = resolved_cfg.get("datasets") or {}

    baseline_frames: list[pd.DataFrame] = []
    compression_frames: list[pd.DataFrame] = []
    recovery_frames: list[pd.DataFrame] = []
    physics_frames: list[pd.DataFrame] = []
    battery_frames: list[pd.DataFrame] = []
    battery_physics_frames: list[pd.DataFrame] = []
    budget_frames: list[pd.DataFrame] = []
    budget_physics_frames: list[pd.DataFrame] = []
    included_datasets: list[str] = []

    for dataset_name, entry in datasets_cfg.items():
        if not entry:
            continue
        used = False

        base_dir = _resolve_stage_dir(entry, "baseline_dir", "baseline", repository)
        if base_dir:
            base_path = resolve_path(repository.root, base_dir)
            csv_path = _first_existing_file([
                base_path / "evaluation" / "train" / split / "grouped_summary.csv",
                base_path / "evaluation" / "train" / "grouped_summary.csv",
                base_path / split / "grouped_summary.csv",
                base_path / "grouped_summary.csv",
            ])
            if csv_path is not None:
                df = pd.read_csv(csv_path)
                df["dataset"] = dataset_name
                baseline_frames.append(df)
                used = True

        comp_dir = _resolve_stage_dir(entry, "compression_dir", "compression", repository)
        if comp_dir:
            comp_path = resolve_path(repository.root, comp_dir)
            csv_path = _first_existing_file([
                comp_path / "evaluation" / split / "summary.csv",
                comp_path / split / "summary.csv",
                comp_path / "evaluation" / "summary.csv",
            ])
            if csv_path is not None:
                df = pd.read_csv(csv_path)
                df["dataset"] = dataset_name
                compression_frames.append(df)
                used = True

        post_dir = _resolve_stage_dir(entry, "postcalibrate_dir", "postcalibration_grid", repository)
        if post_dir:
            _collect_postcalibration_frames(post_dir, dataset_name, split, repository, recovery_frames, physics_frames)
            used = True

        battery_dir = _resolve_stage_dir(entry, "battery_budget_dir", "postcalibration_battery_budget", repository)
        if battery_dir:
            _collect_postcalibration_frames(
                battery_dir, dataset_name, split, repository, battery_frames, battery_physics_frames
            )
            used = True

        budget_dir = _resolve_stage_dir(entry, "label_budget_dir", "postcalibration_label_budget", repository)
        if budget_dir:
            _collect_postcalibration_frames(
                budget_dir, dataset_name, split, repository, budget_frames, budget_physics_frames
            )
            used = True

        if used:
            included_datasets.append(str(dataset_name))

    if not included_datasets:
        raise ValueError("no dataset evaluation directories configured under datasets.<NAME>")

    outputs: dict[str, str | None] = {
        "cross_dataset_baseline_csv": None,
        "cross_dataset_compression_csv": None,
        "cross_dataset_recovery_csv": None,
        "cross_dataset_physics_advantage_csv": None,
        "cross_dataset_battery_budget_csv": None,
        "cross_dataset_battery_budget_physics_advantage_csv": None,
        "cross_dataset_label_budget_csv": None,
        "cross_dataset_label_budget_physics_advantage_csv": None,
    }

    if baseline_frames:
        path = output / "cross_dataset_baseline.csv"
        pd.concat(baseline_frames, ignore_index=True).to_csv(path, index=False)
        outputs["cross_dataset_baseline_csv"] = str(path)

    if compression_frames:
        path = output / "cross_dataset_compression.csv"
        pd.concat(compression_frames, ignore_index=True).to_csv(path, index=False)
        outputs["cross_dataset_compression_csv"] = str(path)

    if recovery_frames:
        all_runs = pd.concat(recovery_frames, ignore_index=True)
        recovery_rows = _aggregate_metrics(
            all_runs,
            ["dataset", "source_tag", "retention", "resolution", "bitwidth", "method"],
            list(METRICS),
        )
        uncal_lookup = {
            (r["dataset"], r["source_tag"]): r
            for r in recovery_rows
            if r["method"] == "none"
        }
        for row in recovery_rows:
            ref = uncal_lookup.get((row["dataset"], row["source_tag"]))
            for metric in METRICS:
                val = row.get(f"{metric}_mean")
                ref_val = ref.get(f"{metric}_mean") if ref else None
                row[f"{metric}_recovery_delta"] = (
                    val - ref_val if val is not None and ref_val is not None else None
                )
        path = output / "cross_dataset_recovery.csv"
        write_csv(path, recovery_rows)
        outputs["cross_dataset_recovery_csv"] = str(path)

    delta_cols = [f"{metric}_delta" for metric in METRICS]

    if physics_frames:
        all_adv = pd.concat(physics_frames, ignore_index=True)
        adv_rows = _aggregate_metrics(
            all_adv,
            ["dataset", "method", "reference_method", "reference_label_fraction"],
            delta_cols,
        )
        path = output / "cross_dataset_physics_advantage.csv"
        write_csv(path, adv_rows)
        outputs["cross_dataset_physics_advantage_csv"] = str(path)

    for prefix, r_frames, a_frames in (
        ("battery_budget", battery_frames, battery_physics_frames),
        ("label_budget", budget_frames, budget_physics_frames),
    ):
        if r_frames:
            all_b = pd.concat(r_frames, ignore_index=True)
            b_rows = _aggregate_metrics(
                all_b,
                ["dataset", "source_tag", "train_battery_count", "label_fraction", "method"],
                list(METRICS),
            )
            path = output / f"cross_dataset_{prefix}.csv"
            write_csv(path, b_rows)
            outputs[f"cross_dataset_{prefix}_csv"] = str(path)

        if a_frames:
            all_b_adv = pd.concat(a_frames, ignore_index=True)
            b_adv_rows = _aggregate_metrics(
                all_b_adv,
                [
                    "dataset",
                    "train_battery_count",
                    "label_fraction",
                    "method",
                    "reference_method",
                    "reference_label_fraction",
                ],
                delta_cols,
            )
            path = output / f"cross_dataset_{prefix}_physics_advantage.csv"
            write_csv(path, b_adv_rows)
            outputs[f"cross_dataset_{prefix}_physics_advantage_csv"] = str(path)

    summary = {
        "status": "success",
        "split": split,
        "datasets": included_datasets,
        "output_dir": str(output),
        **outputs,
    }
    write_yaml(output / "summary.yaml", summary)
    return summary


def main() -> None:
    run_workflow_cli(
        run_cross_dataset_summary,
        default_config_name="workflow/cross_dataset_summary",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
