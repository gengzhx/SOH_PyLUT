"""编排任意数据集的模型超参数搜索、批量多 seed 训练、模型体积与性能统一评价。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.runtime.context import RepositoryContext
from workflows._common import run_workflow_cli
from workflows.baseline.stage import (
    prepare_baseline,
    run_evaluation_stage,
    run_search_stage,
    run_training_stage,
    write_trained_models_index,
)


def run_baseline(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """校验配置，依次执行搜索、多 seed 批量训练、体积统计与统一评价。"""
    from soh_pylut.runtime.context import require_repository_root

    repository = context if context is not None else require_repository_root()
    output, cfg = prepare_baseline(cfg, repository, resume_dir)

    dataset = cfg.get("dataset")
    dataset_root = cfg.get("dataset_root")

    search_models = run_search_stage(
        cfg["search"], repository, output, dataset_root=dataset_root,
    )
    best_params = dict(cfg["search"].get("preset_best_params") or {})
    for model in search_models:
        best_params[model["model"]] = model["best_params"]

    train_models = run_training_stage(
        cfg["train"], best_params, repository, output, dataset_root=dataset_root,
    )

    trained_index_path, pikan_seed0_ckpt = write_trained_models_index(
        output,
        dataset=dataset,
        dataset_root=dataset_root,
        best_params=best_params,
        search_models=search_models,
        train_models=train_models,
    )

    search_dir = output / "evaluation" / "search"
    train_dir = output / "evaluation" / "train"
    search_eval = (
        run_evaluation_stage(
            cfg["summary"], search_models, repository, search_dir, dataset=dataset,
        )
        if search_models
        else None
    )
    train_eval = run_evaluation_stage(
        cfg["summary"], train_models, repository, train_dir, dataset=dataset,
    )
    return {
        "status": "success",
        "dataset": dataset,
        "output_dir": str(output),
        "trained_models_index": str(trained_index_path),
        "pikan_seed0_checkpoint": pikan_seed0_ckpt,
        "search_result": (
            str(output / "experiments" / "search" / "experiment_result.yaml")
            if search_models
            else None
        ),
        "training_results": {
            seed: str(
                output / "experiments" / "final" / f"seed_{seed}" / "experiment_result.yaml"
            )
            for seed in cfg["train"]["seeds"]
        },
        "evaluation_summaries": {
            "search": str(search_dir / "summary.yaml") if search_eval is not None else None,
            "train": str(train_dir / "summary.yaml"),
        },
        "evaluation_csvs": {
            "search": search_eval["summary_csv"] if search_eval is not None else None,
            "train": train_eval["summary_csv"],
            "train_grouped": train_eval["grouped_summary_csv"],
        },
    }


def main() -> None:
    """启动基线实验，或从指定运行目录续跑。"""
    run_workflow_cli(
        run_baseline,
        default_config_name="workflow/soh_baseline",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
