"""通用单数据集全流程编排器：调用阶段 1–4 通用编排函数，按配置切换数据集并支持断点续跑。"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_yaml
from workflows._common import prepare_workflow_dir, run_workflow_cli
from workflows.baseline.run import run_baseline
from workflows.compression.run import run_compression_workflow
from workflows.deployment.stage import run_deployment_workflow
from workflows.postcalibration.run_battery_budget import run_battery_budget_workflow
from workflows.postcalibration.run_evaluate import run_evaluate_workflow
from workflows.postcalibration.run_grid import run_grid_workflow
from workflows.postcalibration.run_label_budget import run_label_budget_workflow
from workflows.postcalibration.run_wrong_physics import run_wrong_physics_workflow


STAGE_RUNNERS = {
    "baseline": run_baseline,
    "compression": run_compression_workflow,
    "postcalibration_grid": run_grid_workflow,
    "postcalibration_battery_budget": run_battery_budget_workflow,
    "postcalibration_label_budget": run_label_budget_workflow,
    "postcalibration_wrong_physics": run_wrong_physics_workflow,
    "postcalibration_eval": run_evaluate_workflow,
    "deployment": run_deployment_workflow,
}


def _compose_stage_config(
    stage_name: str,
    stage_spec: Mapping[str, Any],
    *,
    dataset: str,
    dataset_root: str,
    stages_dir: Path,
    state: Mapping[str, Any],
    root_cfg: Mapping[str, Any],
    repository: RepositoryContext,
) -> dict[str, Any]:
    config_dir = repository.root / "configs"
    base = to_plain_dict(compose_config(
        config_dir,
        config_name=stage_spec["config_name"],
        overrides=list(stage_spec.get("overrides", [])),
    ))
    base["dataset"] = dataset
    if "workflow" in base:
        base["workflow"]["output_dir"] = str(stages_dir)

    if stage_name == "baseline":
        base["dataset_root"] = dataset_root
        return base

    if stage_name == "compression":
        base_res = state.get("baseline") or {}
        trained_index = base_res.get("trained_models_index") or root_cfg.get("trained_models_index")
        ckpt = base_res.get("pikan_seed0_checkpoint") or root_cfg.get("source_checkpoint")
        if trained_index:
            base["compress"]["trained_model_index"] = str(trained_index)
            base["compress"]["source_checkpoint"] = None
        elif ckpt:
            base["compress"]["source_checkpoint"] = str(ckpt)
        return base

    comp_res = state.get("compression") or {}
    compression_index = comp_res.get("compression_index") or root_cfg.get("compression_index")

    if stage_name in (
        "postcalibration_grid",
        "postcalibration_battery_budget",
        "postcalibration_label_budget",
        "postcalibration_wrong_physics",
    ):
        if compression_index:
            base["compression_index"] = str(compression_index)
        base["dataset_root"] = dataset_root
        return base

    if stage_name == "postcalibration_eval":
        if compression_index:
            base["compression_index"] = str(compression_index)
        base["dataset_root"] = dataset_root
        indices = list(root_cfg.get("calibrated_indices") or [])
        for cal_stage in (
            "postcalibration_grid",
            "postcalibration_battery_budget",
            "postcalibration_label_budget",
            "postcalibration_wrong_physics",
        ):
            idx = (state.get(cal_stage) or {}).get("calibrated_index")
            if idx and idx not in indices:
                indices.append(str(idx))
        base["calibrated_indices"] = indices
        return base

    if stage_name == "deployment":
        if compression_index:
            base["compression_index"] = str(compression_index)
        elif base.get("calibrated_index") is None:
            grid_idx = (state.get("postcalibration_grid") or {}).get("calibrated_index")
            if grid_idx:
                base["calibrated_index"] = str(grid_idx)
        return base

    raise ValueError(f"unsupported pipeline stage: {stage_name}")


def run_dataset_pipeline(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """按配置阶段顺序在目标数据集上执行完整实验流水线并支持断点续跑。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)

    dataset = str(resolved_cfg["dataset"])
    dataset_root = str(resolve_path(repository.root, resolved_cfg["dataset_root"]))
    stages = list(resolved_cfg["stages"])
    stages_dir = output / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)

    state_path = output / "pipeline_state.yaml"
    state: dict[str, Any] = read_yaml(state_path) if state_path.is_file() else {}

    for stage_name in stages:
        if stage_name not in STAGE_RUNNERS:
            raise ValueError(f"unknown stage {stage_name!r}; expected one of {tuple(STAGE_RUNNERS)}")

        existing = state.get(stage_name)
        if existing and existing.get("status") == "success":
            continue

        stage_resume = (
            Path(existing["output_dir"])
            if existing and existing.get("output_dir") and Path(existing["output_dir"]).is_dir()
            else None
        )
        runner = STAGE_RUNNERS[stage_name]
        if stage_resume is not None:
            stage_res = runner({}, context=repository, resume_dir=stage_resume)
        else:
            stage_cfg = _compose_stage_config(
                stage_name,
                resolved_cfg[stage_name],
                dataset=dataset,
                dataset_root=dataset_root,
                stages_dir=stages_dir,
                state=state,
                root_cfg=resolved_cfg,
                repository=repository,
            )
            stage_res = runner(stage_cfg, context=repository)

        state[stage_name] = stage_res
        write_yaml(state_path, state)

    return {
        "status": "success",
        "dataset": dataset,
        "dataset_root": dataset_root,
        "output_dir": str(output),
        "pipeline_state": str(state_path),
        "stages": state,
    }


def main() -> None:
    run_workflow_cli(
        run_dataset_pipeline,
        default_config_name="workflow/datasets/hust",
        description=__doc__ or "",
    )


if __name__ == "__main__":
    main()
