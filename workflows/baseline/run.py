"""编排 HUST 六模型损失系数搜索、独立训练、冻结与统一评价。"""

import argparse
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

from report import export_baseline_comparison
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import now_iso, read_yaml, write_yaml


def search_experiment(cfg: dict[str, Any], repository: RepositoryContext) -> dict[str, Any]:
    """加载声明式搜索实验，只注入本次搜索的训练预算、seed 和测试策略。"""
    settings = cfg["baseline"]
    experiment_cfg = to_plain_dict(compose_config(
        repository.root / "configs", config_name=settings["search_config"],
    ))
    for job in experiment_cfg["experiment"]["jobs"]:
        hpo_overrides = [*job.get("overrides", []), *settings["hpo_overrides"]]
        hpo_cfg = to_plain_dict(compose_config(
            repository.root / "configs", config_name=job["config_name"],
            overrides=hpo_overrides,
        ))
        train_overrides = [
            *hpo_cfg["hpo"].get("overrides", []),
            *settings["training_overrides"],
            f"run.experiment={cfg['experiment']['name']}_{job['name']}_search",
            f"run.seed={settings['search_seed']}",
            "run.ckpt_path=null",
            "execution.post_fit_test=false",
        ]
        job["overrides"] = [
            *hpo_overrides,
            f"hpo.overrides={json.dumps(train_overrides)}",
        ]
    return experiment_cfg


def training_experiment(
    cfg: dict[str, Any],
    best_params: dict[str, dict[str, Any]],
    repository: RepositoryContext | None = None,
) -> dict[str, Any]:
    """展开模型 × seed；搜索只传递参数，不复用权重或优化器状态。"""
    settings = cfg["baseline"]
    recipes = cfg.get("experiment", {}).get("jobs")
    experiment_name = cfg.get("experiment", {}).get("name")
    if recipes is None:
        if repository is None or not settings.get("train_config"):
            raise ValueError("baseline workflow requires experiment.jobs or baseline.train_config")
        declared = to_plain_dict(compose_config(
            repository.root / "configs", config_name=settings["train_config"],
        ))
        recipes = declared["experiment"]["jobs"]
        experiment_name = experiment_name or declared["experiment"]["name"]
    jobs = []
    for recipe in recipes:
        model = recipe["name"]
        for seed in settings["seeds"]:
            jobs.append({
                "name": f"{model}_seed_{seed}",
                "type": "train",
                "config_name": recipe["config_name"],
                "overrides": [
                    *recipe.get("overrides", []),
                    *settings["training_overrides"],
                    *[
                        f"{path}={json.dumps(value)}"
                        for path, value in best_params.get(model, {}).items()
                    ],
                    f"run.experiment={experiment_name}_{model}_final",
                    f"run.seed={seed}",
                    "run.ckpt_path=null",
                    "execution.post_fit_test=false",
                ],
            })
    return {"experiment": {
        "name": f"{experiment_name}_final",
        "on_error": "raise",
        "jobs": jobs,
    }}


def describe_plan(cfg: dict[str, Any], repository: RepositoryContext) -> dict[str, Any]:
    """组合搜索及训练配置，返回真实预算；不读数据、不创建目录、不执行训练。"""
    searches = search_experiment(cfg, repository)
    search_calls = 0
    for job in searches["experiment"]["jobs"]:
        hpo = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=job["config_name"], overrides=job["overrides"],
        ))["hpo"]
        # 同时组合内部配方，避免顶层配置有效但训练引用失效。
        compose_config(
            repository.root / "configs", config_name=hpo["training_config"],
            overrides=hpo["overrides"],
        )
        search_calls += hpo["n_trials"]
    training = training_experiment(cfg, {}, repository=repository)
    for job in training["experiment"]["jobs"]:
        compose_config(
            repository.root / "configs", config_name=job["config_name"],
            overrides=job["overrides"],
        )
    return {
        "search_training_calls": search_calls,
        "final_training_calls": len(training["experiment"]["jobs"]),
        "total_training_calls": search_calls + len(training["experiment"]["jobs"]),
        "search_seed": cfg["baseline"]["search_seed"],
        "final_seeds": cfg["baseline"]["seeds"],
        "evaluation_stage": cfg["baseline"]["evaluation_stage"],
        "selection": "validation_mse",
        "primary_metric": "evaluation_rmse",
        "search_experiment": searches,
        "training_experiment": training,
    }


def freeze_candidates(
    experiment: dict[str, Any], best_params: dict[str, Any],
    repository: RepositoryContext,
) -> dict[str, Any]:
    """将全部成功训练的最佳权重、配置和数据身份冻结为显式评价输入。"""
    if experiment["status"] != "success":
        raise ValueError("不能冻结未全部成功的正式训练")
    candidates = []
    for job in experiment["jobs"]:
        config_path = Path(job["config_path"])
        cfg = read_yaml(config_path)
        checkpoint = Path(job["result"]["best_checkpoint"])
        candidates.append({
            "model": job["name"].rsplit("_seed_", 1)[0],
            "seed": cfg["run"]["seed"],
            "config_path": str(config_path.relative_to(repository.root)),
            "checkpoint": str(checkpoint.relative_to(repository.root)),
            "dataset_root": cfg["data"]["dataset_root"],
            "selection": job["result"]["selection"],
        })
    return {
        "schema_version": "frozen-baselines-v1",
        "frozen_at": now_iso(),
        "best_params": deepcopy(best_params),
        "candidates": candidates,
    }


def _run_stage(
    desc: str,
    exp_cfg: dict[str, Any],
    stage_dir: Path,
    repository: RepositoryContext,
) -> dict[str, Any]:
    """带进度条与断点续跑地执行单个实验阶段。"""
    jobs = exp_cfg["experiment"]["jobs"]
    with tqdm(total=len(jobs), desc=desc, unit="job") as bar:
        def _on_update(job: dict[str, Any]) -> None:
            bar.set_postfix_str(f"{job['name']} ({job['status']})")
            bar.update(1)

        return run_experiment(
            exp_cfg,
            context=repository,
            resume_dir=stage_dir.relative_to(repository.root),
            on_job_update=_on_update,
        )


def run_baseline(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """运行配置指定的完整矩阵；支持从中断目录按阶段和 job 断点续跑。"""
    repository = context if context is not None else require_repository_root()
    if resume_dir is not None:
        normalized_resume = (
            resume_dir.relative_to(repository.root)
            if resume_dir.is_absolute() and resume_dir.is_relative_to(repository.root)
            else resume_dir
        )
        output = resolve_under_root(
            repository.root, normalized_resume, allowed_root=RUNS_ROOT,
            field="baseline.resume_dir", allow_absolute=repository.allow_absolute_paths,
        )
        cfg = read_yaml(output / "config.yaml")
    else:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
        output = resolve_under_root(
            repository.root,
            Path(cfg["baseline"]["output_dir"]) / cfg["experiment"]["name"] / run_id,
            allowed_root=RUNS_ROOT, field="baseline.output_dir",
            allow_absolute=repository.allow_absolute_paths,
        )
        output.mkdir(parents=True, exist_ok=False)
        write_yaml(output / "config.yaml", cfg)

    plan = describe_plan(cfg, repository)
    print(f"baseline_output={output}", flush=True)

    # 1. Search 阶段（存在 selected_params.yaml 则跳过）
    search_dir = output / "experiments" / "search"
    selected_file = output / "selected_params.yaml"
    if selected_file.exists():
        best_params = read_yaml(selected_file)["best_params"]
    else:
        searched = _run_stage("Search", plan["search_experiment"], search_dir, repository)
        best_params = {job["name"]: job["result"]["best_params"] for job in searched["jobs"]}
        write_yaml(selected_file, {
            "selection_metric": "validation_mse",
            "search_seed": cfg["baseline"]["search_seed"],
            "best_params": best_params,
        })

    # 2. Training & Freeze 阶段（存在 frozen_models.yaml 则跳过）
    final_dir = output / "experiments" / "final"
    frozen_file = output / "frozen_models.yaml"
    if frozen_file.exists():
        frozen = read_yaml(frozen_file)
    else:
        train_cfg = training_experiment(cfg, best_params, repository=repository)
        trained = _run_stage("Training", train_cfg, final_dir, repository)
        frozen = freeze_candidates(trained, best_params, repository)
        write_yaml(frozen_file, frozen)

    # 3. Evaluation 阶段（存在 summary.yaml 则跳过）
    summary_file = output / "evaluation" / "summary.yaml"
    if summary_file.exists():
        summary = read_yaml(summary_file)
    else:
        summary = export_baseline_comparison(
            frozen, output / "evaluation",
            stage=cfg["baseline"]["evaluation_stage"], context=repository,
        )

    return {
        "status": "success",
        "output_dir": str(output),
        "planned_training_calls": plan["total_training_calls"],
        "search_result": str(search_dir / "experiment_result.yaml"),
        "training_result": str(final_dir / "experiment_result.yaml"),
        "frozen_manifest": str(frozen_file),
        "evaluation_summary": str(summary_file),
        "claim": summary.get("claim"),
    }


def main() -> None:
    """读取同一正式配置；--validate-only 只检查组合，--resume 支持从中断目录续跑。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="workflow/soh_baseline")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    repository = require_repository_root()
    cfg = to_plain_dict(compose_config(
        repository.root / "configs", config_name=args.config_name, overrides=args.overrides,
    ))
    result = (
        describe_plan(cfg, repository)
        if args.validate_only
        else run_baseline(cfg, context=repository, resume_dir=args.resume)
    )
    print(yaml.safe_dump(result, sort_keys=False))


if __name__ == "__main__":
    main()
