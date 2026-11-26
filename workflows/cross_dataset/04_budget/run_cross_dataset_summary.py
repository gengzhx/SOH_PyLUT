"""跨四数据集（HUST/XJTU/MIT/TJU）后校准稳定性、物理优势与少标签优势汇总脚本。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

_CROSS_ROOT = Path(__file__).resolve().parents[1]
if str(_CROSS_ROOT) not in sys.path:
    sys.path.insert(0, str(_CROSS_ROOT))

from cross_common import prepare_workflow_dir, run_workflow_cli
from soh_pylut.evaluation.postcalibration import METRICS
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.io import write_csv, write_yaml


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


def run_cross_dataset_summary(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """汇总四数据集的后校准恢复趋势、物理优势与少标签优势总表。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)

    split = str(resolved_cfg.get("split", "test"))
    datasets_cfg = resolved_cfg.get("datasets") or {}

    recovery_frames: list[pd.DataFrame] = []
    physics_frames: list[pd.DataFrame] = []
    budget_frames: list[pd.DataFrame] = []
    budget_physics_frames: list[pd.DataFrame] = []
    included_datasets: list[str] = []

    for dataset_name, entry in datasets_cfg.items():
        if not entry:
            continue
        used = False
        if entry.get("postcalibrate_dir"):
            eval_dir = _resolve_eval_split_dir(entry["postcalibrate_dir"], split, repository)
            runs_df = pd.read_csv(eval_dir / "runs.csv")
            runs_df.insert(0, "dataset", dataset_name)
            recovery_frames.append(runs_df)
            adv_path = eval_dir / "physics_advantage.csv"
            if adv_path.is_file():
                adv_df = pd.read_csv(adv_path)
                adv_df.insert(0, "dataset", dataset_name)
                physics_frames.append(adv_df)
            used = True

        if entry.get("budget_dir"):
            eval_dir = _resolve_eval_split_dir(entry["budget_dir"], split, repository)
            runs_df = pd.read_csv(eval_dir / "runs.csv")
            runs_df.insert(0, "dataset", dataset_name)
            budget_frames.append(runs_df)
            adv_path = eval_dir / "physics_advantage.csv"
            if adv_path.is_file():
                adv_df = pd.read_csv(adv_path)
                adv_df.insert(0, "dataset", dataset_name)
                budget_physics_frames.append(adv_df)
            used = True

        if used:
            included_datasets.append(str(dataset_name))

    if not included_datasets:
        raise ValueError("no dataset evaluation directories configured under datasets.<NAME>")

    outputs: dict[str, str | None] = {
        "cross_dataset_recovery_csv": None,
        "cross_dataset_physics_advantage_csv": None,
        "cross_dataset_budget_advantage_csv": None,
        "cross_dataset_budget_physics_advantage_csv": None,
    }

    if recovery_frames:
        all_runs = pd.concat(recovery_frames, ignore_index=True)
        recovery_rows = _aggregate_metrics(
            all_runs,
            ["dataset", "source_tag", "retention", "resolution", "bitwidth", "method"],
            list(METRICS),
        )
        # 补充相对同数据集同 source_tag 未校准 (method=none) 的恢复差值与相对改善率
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

    if budget_frames:
        all_budget = pd.concat(budget_frames, ignore_index=True)
        budget_rows = _aggregate_metrics(
            all_budget,
            ["dataset", "source_tag", "train_battery_count", "label_fraction", "method"],
            list(METRICS),
        )
        path = output / "cross_dataset_budget_advantage.csv"
        write_csv(path, budget_rows)
        outputs["cross_dataset_budget_advantage_csv"] = str(path)

    if budget_physics_frames:
        all_b_adv = pd.concat(budget_physics_frames, ignore_index=True)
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
        path = output / "cross_dataset_budget_physics_advantage.csv"
        write_csv(path, b_adv_rows)
        outputs["cross_dataset_budget_physics_advantage_csv"] = str(path)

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
        default_config_name="workflow/cross_dataset/summary",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
