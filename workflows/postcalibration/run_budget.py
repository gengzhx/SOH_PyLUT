"""Step 2：代表性压缩配置在不同电池数与不同标签比例下的后校准实验与阶段统计。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import yaml

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import prepare_workflow_dir, run_stage_matrix_and_eval
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict


def run_budget_workflow(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """执行选定代表性配置的数据量与标签比例矩阵，导出资产并统计保存本阶段结果。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)
    tags = resolved_cfg.get("selection", {}).get("tags")
    return run_stage_matrix_and_eval(
        resolved_cfg, repository=repository, output=output, stage="budget", tags=tags,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="workflow/soh_postcalibration_budget")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repository = require_repository_root()
    cfg: dict[str, Any] = {}
    if args.resume is None:
        cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=args.config_name,
            overrides=args.overrides,
        ))

    result = run_budget_workflow(cfg, context=repository, resume_dir=args.resume)
    print(yaml.safe_dump(result, sort_keys=False), end="")


if __name__ == "__main__":
    main()
