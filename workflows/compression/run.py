"""编排通用模型压缩（单因素梯度 + M×R×B 联合矩阵）与统一性能体积评估。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from workflows._common import run_workflow_cli
from workflows.compression.stage import (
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
    """依次执行压缩矩阵转换与统一性能体积评估，输出索引与汇总表格路径。"""
    repository = context if context is not None else require_repository_root()
    output, cfg = prepare_compression(cfg, repository, resume_dir)

    dataset = cfg.get("dataset")
    models, checkpoint = run_compression_grid_stage(
        cfg["compress"], repository, output, dataset=dataset,
    )

    eval_cfg = cfg.get("evaluation", {})
    eval_result: dict[str, Any] = {}
    if eval_cfg.get("enabled", True):
        eval_result = run_evaluation_stage(
            eval_cfg,
            checkpoint,
            models,
            repository,
            output / "evaluation",
            dataset=dataset,
        )

    return {
        "status": "success",
        "dataset": dataset,
        "output_dir": str(output),
        "source_checkpoint": str(checkpoint),
        "compression_index": str(output / "compressed_models.yaml"),
        "compressed_count": len(models),
        "model_count": eval_result.get("model_count", len(models)),
        "summary_csv": eval_result.get("summary_csv"),
        "summary_yaml": eval_result.get("summary_yaml"),
        "evaluation": eval_result.get("splits", {}),
    }


def main() -> None:
    run_workflow_cli(
        run_compression_workflow,
        default_config_name="workflow/soh_compression",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
