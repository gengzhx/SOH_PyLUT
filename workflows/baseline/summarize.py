"""从 dlrun 保存的实验结果重算 best checkpoint 的综合指标。"""

import argparse
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from soh_pylut.evaluation.evaluator import evaluate_checkpoint
from soh_pylut.evaluation.trajectory import REGRESSION_METRICS
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml


def summarize_baselines(
    experiment: Mapping[str, Any],
    *,
    stage: Literal["val", "test"] = "val",
    full_split: bool = False,
    context: RepositoryContext | None = None,
) -> list[dict[str, Any]]:
    """汇总 train-only 基线实验；失败/未执行项保留状态，不填零分。

    成功项从 job 保存的训练配置重建并评价 best checkpoint。
    不根据评价结果筛选模型，也不把不同 job 当作独立 seed 做统计推断。
    """
    repository = context if context is not None else require_repository_root()
    rows = []
    for job in experiment["jobs"]:
        row = {
            "name": job["name"], "status": job["status"], "stage": stage,
            "config_path": job["config_path"], "error": job.get("error"),
        }
        if job["status"] == "success":
            cfg = read_yaml(repository.root / job["config_path"])
            evaluation = evaluate_checkpoint(
                cfg, job["result"]["best_checkpoint"], stage=stage,
                full_split=full_split, context=repository,
            )
            row.update(
                seed=cfg["run"]["seed"],
                **{key: value for key, value in evaluation.items() if key != "metrics"},
            )
            row.update({
                name: evaluation["metrics"][f"{stage}/y/{name}"]
                for name in REGRESSION_METRICS
            })
        rows.append(row)
    return rows


def main() -> None:
    """重算指定角色的指标；--full-split 显式解除调用方设置的批数限制。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_result", type=Path)
    parser.add_argument("--stage", choices=("val", "test"), default="val")
    parser.add_argument("--full-split", action="store_true")
    args = parser.parse_args()
    repository = require_repository_root()
    source = resolve_under_root(
        repository.root, args.experiment_result, allowed_root=RUNS_ROOT,
        field="experiment_result", allow_absolute=repository.allow_absolute_paths,
    )
    rows = summarize_baselines(
        read_yaml(source), stage=args.stage, full_split=args.full_split,
        context=repository,
    )
    export_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    output = source.parent / "evaluation" / export_id
    output.mkdir(parents=True, exist_ok=False)
    write_yaml(output / "summary.yaml", {
        "source_experiment": str(source),
        "stage": args.stage,
        "full_split": args.full_split,
        "mape_unit": "fraction",
        "rows": rows,
    })
    columns = (
        "name", "status", "stage", "seed", "mae", "mape", "mse", "rmse", "count",
        "batch_limit", "checkpoint", "dataset_root", "config_path", "error",
    )
    write_csv(output / "summary.csv", rows, columns=columns)
    print(output)


if __name__ == "__main__":
    main()
