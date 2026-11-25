"""Step 1：105 个量化 LUT 配置 × 3 种校准方法 × 3 seeds 全数据集后校准与阶段统计。"""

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


def run_grid_workflow(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """执行全量 105 配置后校准矩阵，导出资产并统计保存本阶段结果。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)
    return run_stage_matrix_and_eval(
        resolved_cfg, repository=repository, output=output, stage="grid",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="workflow/soh_postcalibration_grid")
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

    result = run_grid_workflow(cfg, context=repository, resume_dir=args.resume)
    print(yaml.safe_dump(result, sort_keys=False), end="")


if __name__ == "__main__":
    main()
