"""编排网格化模型压缩与统一性能评估。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import yaml

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from stage import (
    prepare_compression,
    run_compression_grid_stage,
    run_evaluation_stage,
)


def run_compression_workflow(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """依次执行网格压缩与统一评估，输出汇总表格路径。"""
    repository = context if context is not None else require_repository_root()
    output, cfg = prepare_compression(cfg, repository, resume_dir)

    models = run_compression_grid_stage(cfg["compress"], repository, output)
    eval_dir = output / "evaluation"
    rows = run_evaluation_stage(
        cfg["evaluation"],
        cfg["compress"]["source_checkpoint"],
        models,
        repository,
        eval_dir,
    )
    return {
        "status": "success",
        "output_dir": str(output),
        "model_count": len(rows),
        "summary_csv": str(eval_dir / "summary.csv"),
        "summary_yaml": str(eval_dir / "summary.yaml"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="workflow/soh_compression")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repository = require_repository_root()
    cfg = {}
    if args.resume is None:
        cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=args.config_name,
            overrides=args.overrides,
        ))

    result = run_compression_workflow(cfg, context=repository, resume_dir=args.resume)
    print(yaml.safe_dump(result, sort_keys=False), end="")


if __name__ == "__main__":
    main()