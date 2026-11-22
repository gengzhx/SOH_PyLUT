"""编排 HUST 六模型损失系数搜索、独立训练、冻结与统一评价。"""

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
    prepare_baseline,
    run_evaluation_stage,
    run_search_stage,
    run_training_stage,
)

def run_baseline(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """校验配置，依次执行搜索、训练冻结和统一评价。"""
    repository = context if context is not None else require_repository_root()

    output, cfg = prepare_baseline(cfg, repository, resume_dir)

    search_models = run_search_stage(cfg["search"], repository, output)
    best_params = {model["model"]: model["best_params"] for model in search_models}
    train_models = run_training_stage(cfg["train"], best_params, repository, output)

    search_dir = output / "evaluation" / "search"
    train_dir = output / "evaluation" / "train"
    run_evaluation_stage(cfg["summary"], search_models, repository, search_dir)
    run_evaluation_stage(cfg["summary"], train_models, repository, train_dir)
    return {
        "status": "success",
        "output_dir": str(output),
        "search_result": str(
            output / "experiments" / "search" / "experiment_result.yaml"
        ),
        "training_results": {
            seed: str(
                output / "experiments" / "final" / f"seed_{seed}" / "experiment_result.yaml"
            )
            for seed in cfg["train"]["seeds"]
        },
        "evaluation_summaries": {
        "search": str(search_dir / "summary.yaml"),
        "train": str(train_dir / "summary.yaml"),
    },
    }
def main() -> None:
    """启动基线实验，或从指定运行目录续跑。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="workflow/soh_baseline")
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

    result = run_baseline(cfg, context=repository, resume_dir=args.resume)
    print(yaml.safe_dump(result, sort_keys=False))


if __name__ == "__main__":
    main()