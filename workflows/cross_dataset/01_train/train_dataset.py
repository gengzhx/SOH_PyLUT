"""阶段 2 通用实现：单数据集 PIKAN 训练（复用 HUST 最优损失权重）与 Val/Test 评估。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_CROSS_ROOT = Path(__file__).resolve().parents[1]
if str(_CROSS_ROOT) not in sys.path:
    sys.path.insert(0, str(_CROSS_ROOT))

from cross_common import prepare_workflow_dir
from soh_pylut.evaluation.evaluator import evaluate_checkpoint
from soh_pylut.evaluation.trajectory import (
    summarize_trajectories_by_battery,
    summarize_trajectory_dynamics,
)
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml


def run_train_dataset(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """在指定数据集上训练单个 PIKAN 模型，并评估最佳 checkpoint 的回归与动力学指标。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)

    dataset = str(resolved_cfg["dataset"])
    dataset_root = resolve_path(repository.root, resolved_cfg["dataset_root"])
    train_spec = resolved_cfg["train"]
    index_path = output / "trained_model.yaml"

    if index_path.is_file():
        trained = read_yaml(index_path)
    else:
        overrides = [
            *train_spec.get("overrides", []),
            f"data.dataset_root={dataset_root}",
            f"run.experiment=soh_pikan_{dataset.lower()}",
            f"run.path={output / 'train_run'}",
            f"run.seed={train_spec['seed']}",
            f"task.alpha={train_spec['alpha']}",
            f"task.beta={train_spec['beta']}",
            "execution.post_fit_test=false",
        ]
        train_cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=train_spec["config_name"],
            overrides=overrides,
        ))
        train_res = run_train(train_cfg, context=repository)
        trained = {
            "dataset": dataset,
            "dataset_root": str(dataset_root),
            "seed": train_spec["seed"],
            "alpha": train_spec["alpha"],
            "beta": train_spec["beta"],
            "run_dir": str(train_res["run_dir"]),
            "best_checkpoint": str(train_res["best_checkpoint"]),
            "train_config": str(Path(train_res["run_dir"]) / "config.yaml"),
        }
        write_yaml(index_path, trained)

    eval_cfg = resolved_cfg.get("evaluation", {})
    eval_outputs: dict[str, Any] = {}
    if eval_cfg.get("enabled", True):
        source_cfg = read_yaml(Path(trained["train_config"]))
        for split in eval_cfg.get("splits", ["val", "test"]):
            evaluated = evaluate_checkpoint(
                source_cfg,
                trained["best_checkpoint"],
                stage=split,
                full_split=True,
                collect_trajectories=True,
                context=repository,
            )
            per_battery = summarize_trajectories_by_battery(evaluated["trajectories"])
            dynamics = summarize_trajectory_dynamics(per_battery)
            split_dir = output / "evaluation" / split
            split_dir.mkdir(parents=True, exist_ok=True)
            write_csv(split_dir / "per_battery_metrics.csv", per_battery)

            prefix = f"{split}/y/"
            reg_metrics = {
                key[len(prefix):]: value
                for key, value in evaluated["metrics"].items()
                if key.startswith(prefix)
            }
            summary = {
                "dataset": dataset,
                "split": split,
                "checkpoint": trained["best_checkpoint"],
                "metrics": {**reg_metrics, **dynamics},
                "per_battery_csv": str(split_dir / "per_battery_metrics.csv"),
            }
            write_yaml(split_dir / "summary.yaml", summary)
            eval_outputs[split] = summary

    return {
        "status": "success",
        "dataset": dataset,
        "output_dir": str(output),
        "trained_model_index": str(index_path),
        "best_checkpoint": trained["best_checkpoint"],
        "evaluation": eval_outputs,
    }
