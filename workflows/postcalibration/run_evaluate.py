"""Step 3：汇总未校准参照与各后校准阶段资产，在指定 split 上统一评估与整理论文数据。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import yaml

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import load_compression_items, prepare_workflow_dir
from soh_pylut.evaluation.postcalibration import evaluate_postcalibration_assets
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml


def run_evaluate_workflow(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """合并未校准基线与多阶段校准资产，输出完整的回归/拐点/诊断/成本/对比表格。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)

    _, baseline_models = load_compression_items(
        resolved_cfg["compression_index"],
        repository,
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
        "output_dir": str(output),
        "baseline_count": len(baseline_models),
        "calibrated_count": len(calibrated_models),
        "evaluation": evaluation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="workflow/soh_postcalibration_eval")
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

    result = run_evaluate_workflow(cfg, context=repository, resume_dir=args.resume)
    print(yaml.safe_dump(result, sort_keys=False), end="")


if __name__ == "__main__":
    main()
