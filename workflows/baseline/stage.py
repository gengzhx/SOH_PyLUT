from copy import deepcopy
from datetime import UTC, datetime
import json
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

from tqdm.auto import tqdm
import yaml

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import now_iso, read_yaml, write_yaml
from soh_pylut.evaluation.evaluator import evaluate_checkpoint
from soh_pylut.evaluation.trajectory import summarize_trajectories_by_battery


def prepare_baseline(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    resume_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """加载阶段实验清单并保存运行快照；续跑时直接读取原快照。"""
    if resume_dir is not None:
        output = resolve_path(repository.root, resume_dir)
        return output, read_yaml(output / "config.yaml")

    cfg = deepcopy(cfg)
    workflow = cfg["workflow"]
    config_dir = repository.root / "configs"

    for stage_name in ("search", "train"):
        stage_cfg = cfg[stage_name]
        experiment_cfg = to_plain_dict(compose_config(
            config_dir,
            config_name=stage_cfg["config_name"],
            overrides=stage_cfg["overrides"],
        ))
        stage_cfg["experiment"] = experiment_cfg["experiment"]
        stage_cfg["workflow_name"] = workflow["name"]

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{timestamp}-{uuid4().hex[:8]}"
    output = resolve_path(
        repository.root,
        Path(workflow["output_dir"]) / workflow["name"] / run_id,
    )
    output.mkdir(parents=True, exist_ok=False)
    write_yaml(output / "config.yaml", cfg)
    return output, cfg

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
        }
        models.append(model)
        if is_search:
            model["best_params"] = result["best_params"]
    return models


def run_search_stage(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    output: Path,
) -> list[dict[str, Any]]:
    """执行 HPO 清单，返回每个搜索 job 的最优模型。"""
    result = run_experiment(
        {"experiment": cfg["experiment"]},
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
) -> list[dict[str, Any]]:
    """每个 seed 执行一次六模型实验，返回各次训练的最佳模型。"""
    models = []
    final_dir = output / "experiments" / "final"
    for seed in cfg["seeds"]:
        experiment = deepcopy(cfg["experiment"])
        for job in experiment["jobs"]:
            model = job["name"]
            job["overrides"] = [
                *job.get("overrides", []),
                *cfg["training_overrides"],
                *(f"{key}={json.dumps(value)}"
                  for key, value in best_params.get(model, {}).items()),
                f"run.experiment={cfg['workflow_name']}_{model}_final",
                f"run.seed={seed}",
                "run.ckpt_path=null",
                "execution.post_fit_test=false",
            ]

        result = run_experiment(
            {"experiment": experiment},
            context=repository,
            resume_dir=final_dir / f"seed_{seed}",
            show_progress=True,
        )
        models.extend(collect_models(result, repository))

    return models


def run_evaluation_stage(
    cfg: dict[str, Any],
    models: list[dict[str, Any]],
    repository: RepositoryContext,
    output: Path,
) -> dict[int, dict[str, Any]]:
    """在指定 split 上评价一组最佳 checkpoint，写入 output/summary.yaml。"""
    summary = {}

    for index, model in enumerate(models, start=1):
        train_cfg = read_yaml(repository.root / model["config_path"])
        result = evaluate_checkpoint(
            train_cfg,
            model["checkpoint"],
            stage=cfg["split"],
            full_split=True,
            collect_trajectories=True,
            context=repository,
        )

        # 保留原来的逐电池拐点误差口径，但不单独保存轨迹或逐电池结果。
        batteries = summarize_trajectories_by_battery(result["trajectories"])
        knee_errors = [
            row["knee_error_percent"]
            for row in batteries
            if row["knee_error_percent"] is not None
        ]
        summary[index] = {
            "config": train_cfg,
            "path": result["checkpoint"],
            "metrics": {
                **result["metrics"],
                "knee_error_percent": (
                    sum(knee_errors) / len(knee_errors) if knee_errors else None
                ),
            },
        }

    write_yaml(output / "summary.yaml", summary)
    return summary