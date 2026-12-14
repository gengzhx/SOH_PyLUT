"""汇总未校准参照与各后校准阶段资产，在指定 split 上统一评估与输出汇总表格。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.evaluation.postcalibration import evaluate_postcalibration_assets
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.io import read_yaml
from workflows._common import prepare_workflow_dir, run_workflow_cli
from workflows.postcalibration.common import load_compression_items


def run_evaluate_workflow(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """合并未校准基线与多阶段校准资产，输出完整的回归/拐点/诊断/成本/对比表格。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)

    tags = (resolved_cfg.get("selection") or {}).get("tags")
    _, baseline_models = load_compression_items(
        resolved_cfg["compression_index"],
        repository,
        tags=tags,
        include_float=resolved_cfg.get("include_float_lut", True),
    )

    calibrated_models: list[dict[str, Any]] = []
    for index_path in resolved_cfg.get("calibrated_indices", []):
        data = read_yaml(resolve_path(repository.root, index_path))
        calibrated_models.extend(data["models"])

    eval_cfg = resolved_cfg["evaluation"]
    evaluation = evaluate_postcalibration_assets(
        [*baseline_models, *calibrated_models],
        resolve_path(repository.root, resolved_cfg["dataset_root"]),
        output / "evaluation",
        splits=eval_cfg["splits"],
        device=eval_cfg["device"],
        batch_size=eval_cfg["batch_size"],
        oracle_samples=eval_cfg["oracle_samples"],
        max_pairs=eval_cfg.get("max_pairs"),
    )
    return {
        "status": "success",
        "dataset": resolved_cfg.get("dataset"),
        "output_dir": str(output),
        "baseline_count": len(baseline_models),
        "calibrated_count": len(calibrated_models),
        "evaluation": evaluation,
    }


def main() -> None:
    run_workflow_cli(
        run_evaluate_workflow,
        default_config_name="workflow/soh_postcalibration_eval",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
