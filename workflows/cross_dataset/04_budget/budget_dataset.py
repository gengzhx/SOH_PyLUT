"""阶段 5 通用实现：单数据集不同训练电池数与标签比例下的后校准与评估。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_CROSS_ROOT = Path(__file__).resolve().parents[1]
if str(_CROSS_ROOT) not in sys.path:
    sys.path.insert(0, str(_CROSS_ROOT))

from cross_common import prepare_workflow_dir, run_postcalibration_stage
from soh_pylut.runtime.context import RepositoryContext, require_repository_root


def run_budget_dataset(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """在指定数据集上执行不同数据量与标签比例的后校准矩阵与评估。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)
    tags = (resolved_cfg.get("selection") or {}).get("tags")
    return run_postcalibration_stage(
        resolved_cfg,
        repository=repository,
        output=output,
        stage="budget",
        tags=tags,
        include_float=False,
    )
