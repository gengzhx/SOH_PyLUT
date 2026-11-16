"""从 dlrun 保存的实验结果重算 best checkpoint 的综合指标。"""

import argparse
import csv
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from soh_pylut.evaluation.baselines import summarize_baselines
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.io import read_yaml, write_yaml


def main() -> None:
    """默认只汇总 smoke 验证集；--full-split 显式解除评价批数限制。"""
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
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
