"""通用基础模型训练工作流阶段实现：HPO、多 seed 批量训练、体积与性能统一评价。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.compression.cost import tensor_bytes
from soh_pylut.evaluation.evaluator import evaluate_checkpoint
from soh_pylut.evaluation.trajectory import (
    REGRESSION_METRICS,
    aggregate_seed_metrics,
    summarize_trajectories_by_battery,
    summarize_trajectory_dynamics,
)
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.runners.components import build_model
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml
from workflows._common import prepare_workflow_dir


def prepare_baseline(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    resume_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """加载阶段实验清单并保存运行快照；续跑时直接读取原快照。"""
    if resume_dir is not None:
        return prepare_workflow_dir(cfg, repository, resume_dir)

    prepared = deepcopy(cfg)
    workflow = prepared["workflow"]
    config_dir = repository.root / "configs"

    for stage_name in ("search", "train"):
        stage_cfg = prepared[stage_name]
        experiment_cfg = to_plain_dict(compose_config(
            config_dir,
            config_name=stage_cfg["config_name"],
            overrides=stage_cfg["overrides"],
        ))
        stage_cfg["experiment"] = experiment_cfg["experiment"]
        stage_cfg["workflow_name"] = workflow["name"]

    return prepare_workflow_dir(prepared, repository, resume_dir=None)


def collect_models(
    experiment: dict[str, Any],
    repository: RepositoryContext,
) -> list[dict[str, Any]]:
    """从成功的搜索或训练实验中提取最佳 checkpoint 及其实际训练配置。"""
    if experiment["status"] != "success":
        raise RuntimeError(f"实验未全部成功：{experiment['name']}")

    models = []
    for job in experiment["jobs"]:
        result = job["result"]
        is_search = job["type"] == "hpo"
        if is_search:
            config_path = result["best_train_config_path"]
            train_result = result["best_train_result"]
            train_cfg = result["best_train_config"]
        else:
            config_path = job["config_path"]
            train_result = result
            train_cfg = read_yaml(repository.root / config_path)

        model = {
            "source": "search" if is_search else "final",
            "model": job["name"],
            "seed": train_cfg["run"]["seed"],
            "config_path": config_path,
            "checkpoint": train_result["best_checkpoint"],
            "selection_best_score": (
                (train_result.get("selection") or {}).get("best_score")
            ),
        }
        models.append(model)
        if is_search:
            model["best_params"] = result["best_params"]
    return models


def _inject_hpo_dataset_override(
    experiment: dict[str, Any],
    dataset_root: str | None,
    repository: RepositoryContext,
) -> dict[str, Any]:
    if not dataset_root:
        return experiment
    resolved_root = str(resolve_path(repository.root, dataset_root))
    updated = deepcopy(experiment)
    config_dir = repository.root / "configs"
    for job in updated["jobs"]:
        job_overrides = list(job.get("overrides", []))
        hpo_cfg = to_plain_dict(compose_config(
            config_dir,
            config_name=job["config_name"],
            overrides=job_overrides,
        ))["hpo"]
        merged_trial_overrides = [
            item
            for item in hpo_cfg.get("overrides", [])
            if not str(item).startswith("data.dataset_root=")
        ]
        merged_trial_overrides.append(f"data.dataset_root={resolved_root}")
        job["overrides"] = [
            *job_overrides,
            f"hpo.overrides={json.dumps(merged_trial_overrides)}",
        ]
    return updated


def run_search_stage(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    output: Path,
    *,
    dataset_root: str | None = None,
) -> list[dict[str, Any]]:
    """执行 HPO 清单（或按配置跳过），返回每个搜索 job 的最优模型。"""
    if not cfg.get("enabled", True):
        return []
    experiment = _inject_hpo_dataset_override(cfg["experiment"], dataset_root, repository)
    result = run_experiment(
        {"experiment": experiment},
        context=repository,
        resume_dir=output / "experiments" / "search",
        show_progress=True,
    )
    return collect_models(result, repository)


def run_training_stage(
    cfg: dict[str, Any],
    best_params: dict[str, dict[str, Any]],
    repository: RepositoryContext,
    output: Path,
    *,
    dataset_root: str | None = None,
) -> list[dict[str, Any]]:
    """每个 seed 执行一次模型批量训练，返回各次训练的最佳模型。"""
    models = []
    final_dir = output / "experiments" / "final"
    resolved_root = str(resolve_path(repository.root, dataset_root)) if dataset_root else None
    for seed in cfg["seeds"]:
        experiment = deepcopy(cfg["experiment"])
        for job in experiment["jobs"]:
            model = job["name"]
            overrides = [
                *job.get("overrides", []),
                *cfg["training_overrides"],
                *(f"{key}={json.dumps(value)}"
                  for key, value in best_params.get(model, {}).items()),
                f"run.experiment={cfg['workflow_name']}_{model}_final",
                f"run.seed={seed}",
                "run.ckpt_path=null",
                "execution.post_fit_test=false",
            ]
            if resolved_root is not None:
                overrides.append(f"data.dataset_root={resolved_root}")
            job["overrides"] = overrides

        result = run_experiment(
            {"experiment": experiment},
            context=repository,
            resume_dir=final_dir / f"seed_{seed}",
            show_progress=True,
        )
        models.extend(collect_models(result, repository))

    return models


def _measure_model_size(
    train_cfg: dict[str, Any],
    checkpoint: str | Path,
    repository: RepositoryContext,
) -> dict[str, int]:
    ckpt_path = resolve_path(repository.root, checkpoint)
    model = build_model(train_cfg["model"])
    initialize_model(model, ckpt_path, checkpoint_prefix="model.")
    solution = getattr(model, "solution_u", model)
    return {
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "parameter_bytes": int(sum(p.numel() * p.element_size() for p in model.parameters())),
        "model_state_bytes": int(tensor_bytes(model)),
        "solution_parameter_count": int(sum(p.numel() for p in solution.parameters())),
        "solution_state_bytes": int(tensor_bytes(solution)),
        "checkpoint_bytes": int(ckpt_path.stat().st_size),
    }


def _evaluate_split(
    split: str,
    models: list[dict[str, Any]],
    repository: RepositoryContext,
    output: Path,
    *,
    dataset: str | None = None,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    summary_yaml_data: dict[int, dict[str, Any]] = {}
    flat_rows: list[dict[str, Any]] = []
    per_battery_rows: list[dict[str, Any]] = []

    for index, model in enumerate(models, start=1):
        train_cfg = read_yaml(repository.root / model["config_path"])
        result = evaluate_checkpoint(
            train_cfg,
            model["checkpoint"],
            stage=split,
            full_split=True,
            collect_trajectories=True,
            context=repository,
        )
        size = _measure_model_size(train_cfg, result["checkpoint"], repository)
        batteries = summarize_trajectories_by_battery(result["trajectories"])
        dynamics = summarize_trajectory_dynamics(batteries)

        prefix = f"{split}/y/"
        reg_metrics = {
            key[len(prefix):]: value
            for key, value in result["metrics"].items()
            if key.startswith(prefix)
        }
        summary_yaml_data[index] = {
            "model": model["model"],
            "seed": model["seed"],
            "config": train_cfg,
            "path": result["checkpoint"],
            "metrics": {
                **result["metrics"],
                **dynamics,
            },
            "size": size,
        }
        flat_rows.append({
            "dataset": dataset,
            "source": model["source"],
            "model": model["model"],
            "seed": model["seed"],
            "split": split,
            **reg_metrics,
            **dynamics,
            **size,
            "checkpoint": result["checkpoint"],
        })
        per_battery_rows.extend({
            "dataset": dataset,
            "model": model["model"],
            "seed": model["seed"],
            "split": split,
            **row,
        } for row in batteries)

    eval_metrics = (
        *REGRESSION_METRICS[:-1],
        "knee_error_percent",
        "monotonicity_violation_rate",
        "eol_bias_mean",
        "mean_absolute_eol_bias",
    )
    grouped = aggregate_seed_metrics(flat_rows, group_key="model", metrics=eval_metrics)
    size_lookup = {
        row["model"]: {
            key: row[key]
            for key in (
                "parameter_count",
                "parameter_bytes",
                "model_state_bytes",
                "solution_parameter_count",
                "solution_state_bytes",
                "checkpoint_bytes",
            )
        }
        for row in flat_rows
    }
    grouped_rows = [
        {"dataset": dataset, "split": split, **row, **size_lookup.get(row["model"], {})}
        for row in grouped
    ]

    write_yaml(output / "summary.yaml", summary_yaml_data)
    write_csv(output / "summary.csv", flat_rows)
    write_csv(output / "grouped_summary.csv", grouped_rows)
    write_csv(output / "per_battery_metrics.csv", per_battery_rows)
    return {
        "split": split,
        "summary_yaml": str(output / "summary.yaml"),
        "summary_csv": str(output / "summary.csv"),
        "grouped_summary_csv": str(output / "grouped_summary.csv"),
        "per_battery_csv": str(output / "per_battery_metrics.csv"),
    }


def run_evaluation_stage(
    cfg: dict[str, Any],
    models: list[dict[str, Any]],
    repository: RepositoryContext,
    output: Path,
    *,
    dataset: str | None = None,
) -> dict[str, Any]:
    """在指定 splits 上评价一组最佳 checkpoint（含性能与体积），写入 summary.yaml 与 CSV。"""
    splits = list(cfg.get("splits") or [cfg["split"]])
    if len(splits) == 1:
        return _evaluate_split(splits[0], models, repository, output, dataset=dataset)

    by_split: dict[str, Any] = {}
    for split in splits:
        by_split[split] = _evaluate_split(split, models, repository, output / split, dataset=dataset)

    primary = "test" if "test" in by_split else splits[-1]
    primary_dir = Path(by_split[primary]["summary_yaml"]).parent
    for fname in ("summary.yaml", "summary.csv", "grouped_summary.csv", "per_battery_metrics.csv"):
        src = primary_dir / fname
        if src.is_file():
            (output / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "primary_split": primary,
        "splits": by_split,
        "summary_yaml": str(output / "summary.yaml"),
        "summary_csv": str(output / "summary.csv"),
        "grouped_summary_csv": str(output / "grouped_summary.csv"),
        "per_battery_csv": str(output / "per_battery_metrics.csv"),
    }


def write_trained_models_index(
    output: Path,
    *,
    dataset: str | None,
    dataset_root: str | None,
    best_params: dict[str, dict[str, Any]],
    search_models: list[dict[str, Any]],
    train_models: list[dict[str, Any]],
) -> tuple[Path, str | None]:
    """保存标准化模型索引文件，并自动定位 seed=0 的 PIKAN 最佳 Val checkpoint。"""
    pikan_seed0_ckpt: str | None = None
    for item in train_models:
        if item["model"] == "pikan" and item["seed"] == 0:
            pikan_seed0_ckpt = str(item["checkpoint"])
            break
    if pikan_seed0_ckpt is None:
        for item in train_models:
            if item["model"] == "pikan":
                pikan_seed0_ckpt = str(item["checkpoint"])
                break

    index_path = output / "trained_models.yaml"
    write_yaml(index_path, {
        "dataset": dataset,
        "dataset_root": dataset_root,
        "best_params": best_params,
        "pikan_seed0_checkpoint": pikan_seed0_ckpt,
        "search_models": search_models,
        "models": train_models,
    })
    return index_path, pikan_seed0_ckpt
