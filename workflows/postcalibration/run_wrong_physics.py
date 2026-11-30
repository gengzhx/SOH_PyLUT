"""错误物理负对照实验：M100-R16-B8 / M25-R8-B4 / M12.5-R4-B4 × 1/全部电池 × 5 物理条件 × 3 seeds。"""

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


def run_wrong_physics_workflow(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """执行纯数据、正常物理、打乱、0.7× 与 1.3× 五组物理对照实验与评估。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)
    tags = (resolved_cfg.get("selection") or {}).get("tags")
    return run_stage_matrix_and_eval(
        resolved_cfg,
        repository=repository,
        output=output,
        stage="wrong_physics",
        tags=tags,
    )


def main() -> None:
    run_workflow_cli(
        run_wrong_physics_workflow,
        default_config_name="workflow/soh_postcalibration_wrong_physics",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
