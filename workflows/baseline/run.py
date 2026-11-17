"""编排 HUST 六模型损失系数搜索、独立训练、冻结与统一评价。"""

import argparse
from copy import deepcopy
from datetime import UTC, datetime
import json
from pathlib import Path
import subprocess
import traceback
from typing import Any
from uuid import uuid4

import torch
import yaml

from soh_pylut.evaluation.comparison import export_baseline_comparison
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import file_hashe, now_iso, read_yaml, write_yaml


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
    cfg: dict[str, Any], best_params: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """展开模型 × seed；搜索只传递参数，不复用权重或优化器状态。"""
    settings = cfg["baseline"]
    jobs = []
    for recipe in cfg["experiment"]["jobs"]:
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
                    f"run.experiment={cfg['experiment']['name']}_{model}_final",
                    f"run.seed={seed}",
                    "run.ckpt_path=null",
                    "execution.post_fit_test=false",
                ],
            })
    return {"experiment": {
        "name": f"{cfg['experiment']['name']}_final",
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
    training = training_experiment(cfg, {})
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
        dataset_manifest = repository.root / cfg["data"]["dataset_root"] / "dataset.yaml"
        candidates.append({
            "model": job["name"].rsplit("_seed_", 1)[0],
            "seed": cfg["run"]["seed"],
            "config_path": str(config_path.relative_to(repository.root)),
            "config_sha256": file_hashe(config_path),
            "checkpoint": str(checkpoint.relative_to(repository.root)),
            "checkpoint_sha256": file_hashe(checkpoint),
            "dataset_root": cfg["data"]["dataset_root"],
            "dataset_manifest_sha256": file_hashe(dataset_manifest),
            "selection": job["result"]["selection"],
        })
    return {
        "schema_version": "frozen-baselines-v1",
        "frozen_at": now_iso(),
        "best_params": deepcopy(best_params),
        "candidates": candidates,
    }


def run_baseline(
    cfg: dict[str, Any], *, context: RepositoryContext | None = None,
) -> dict[str, Any]:
    """运行配置指定的完整矩阵；候选冻结后才进入指定角色的离线评价。"""
    repository = context if context is not None else require_repository_root()
    plan = describe_plan(cfg, repository)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    output = resolve_under_root(
        repository.root,
        Path(cfg["baseline"]["output_dir"]) / cfg["experiment"]["name"] / run_id,
        allowed_root=RUNS_ROOT, field="baseline.output_dir",
        allow_absolute=repository.allow_absolute_paths,
    )
    output.mkdir(parents=True, exist_ok=False)
    print(f"baseline_output={output}", flush=True)
    write_yaml(output / "config.yaml", cfg)
    write_yaml(output / "plan.yaml", plan)
    state = {
        "schema_version": "baseline-workflow-v1",
        "status": "running",
        "phase": "search",
        "started_at": now_iso(),
        "finished_at": None,
        "output_dir": str(output),
        "planned_training_calls": plan["total_training_calls"],
        "evaluation_stage": cfg["baseline"]["evaluation_stage"],
        "search_result": None,
        "training_result": None,
        "frozen_manifest": None,
        "evaluation_summary": None,
        "error": None,
    }
    provenance = {
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository.root, text=True,
        ).strip() if (repository.root / ".git").exists() else None,
        "torch_version": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "source_sha256": {
            str(path.relative_to(repository.root)): file_hashe(path)
            for directory, pattern in (("src/soh_pylut", "*.py"), ("configs", "*.yaml"), ("workflows/baseline", "*.py"))
            for path in sorted((repository.root / directory).rglob(pattern))
        },
    }
    write_yaml(output / "provenance.yaml", provenance)
    write_yaml(output / "workflow_result.yaml", state)
    try:
        search_cfg = plan["search_experiment"]
        search_cfg["experiment"]["output_dir"] = str(output.relative_to(repository.root) / "experiments")
        searched = run_experiment(search_cfg, context=repository)
        state["search_result"] = str(Path(searched["output_dir"]) / "experiment_result.yaml")
        best_params = {
            job["name"]: job["result"]["best_params"] for job in searched["jobs"]
        }
        write_yaml(output / "selected_params.yaml", {
            "selection_metric": "validation_mse",
            "search_seed": cfg["baseline"]["search_seed"],
            "best_params": best_params,
        })
        state["phase"] = "training"
        write_yaml(output / "workflow_result.yaml", state)
        train_cfg = training_experiment(cfg, best_params)
        train_cfg["experiment"]["output_dir"] = str(output.relative_to(repository.root) / "experiments")
        trained = run_experiment(train_cfg, context=repository)
        state["training_result"] = str(Path(trained["output_dir"]) / "experiment_result.yaml")
        frozen = freeze_candidates(trained, best_params, repository)
        state["frozen_manifest"] = str(write_yaml(output / "frozen_models.yaml", frozen))
        state["phase"] = "evaluation"
        write_yaml(output / "workflow_result.yaml", state)
        export_baseline_comparison(
            frozen, output / "evaluation",
            stage=cfg["baseline"]["evaluation_stage"], context=repository,
        )
        state["evaluation_summary"] = str(output / "evaluation" / "summary.yaml")
        state["status"] = "success"
        state["phase"] = "complete"
        state["finished_at"] = now_iso()
        write_yaml(output / "workflow_result.yaml", state)
        return state
    except BaseException as error:
        state["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, InterruptedError)) else "failed"
        state["finished_at"] = now_iso()
        state["error"] = {"type": type(error).__name__, "message": str(error)}
        (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        write_yaml(output / "workflow_result.yaml", state)
        raise


def main() -> None:
    """读取同一正式配置；--validate-only 只检查组合，规模变化由 overrides 表达。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="experiment/soh_baseline")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    repository = require_repository_root()
    cfg = to_plain_dict(compose_config(
        repository.root / "configs", config_name=args.config_name, overrides=args.overrides,
    ))
    result = describe_plan(cfg, repository) if args.validate_only else run_baseline(cfg, context=repository)
    print(yaml.safe_dump(result, sort_keys=False))


if __name__ == "__main__":
    main()
