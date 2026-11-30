"""后校准主网格：105 个量化 LUT 配置 × 3 种校准方法 × 3 seeds 全数据集后校准。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from workflows._common import prepare_workflow_dir, run_workflow_cli
from workflows.postcalibration.common import run_stage_matrix_and_eval


def run_grid_workflow(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """执行全量 105 配置后校准矩阵，导出资产并统计保存本阶段结果。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)
    tags = (resolved_cfg.get("selection") or {}).get("tags")
    include_float = bool(resolved_cfg.get("include_float_lut", False))
    return run_stage_matrix_and_eval(
        resolved_cfg,
        repository=repository,
        output=output,
        stage="grid",
        tags=tags,
        include_float=include_float,
    )


def main() -> None:
    run_workflow_cli(
        run_grid_workflow,
        default_config_name="workflow/soh_postcalibration_grid",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
