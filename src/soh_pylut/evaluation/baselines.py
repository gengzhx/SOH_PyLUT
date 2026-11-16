"""通过原 Task 重算最佳模型指标，不使用 fit 结束时的指标代替。"""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import torch

from soh_pylut.runners.components import build_datamodule, build_model, build_task
from soh_pylut.runners.lightning_state import require_not_interrupted, snapshot_metrics
from soh_pylut.runners.trainer_factory import build_trainer
from soh_pylut.runtime.context import (
    RepositoryContext, RunContext, require_repository_root,
)
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.io import read_yaml


def evaluate_checkpoint(
    cfg: Mapping[str, Any],
    checkpoint: str | Path,
    *,
    stage: Literal["val", "test"] = "val",
    full_split: bool = False,
    context: RepositoryContext | None = None,
) -> dict[str, Any]:
    """重建组件并加载 checkpoint，返回预测误差和实际样本数。

    cfg 是该训练的已解析配置；默认保留 smoke 的 batch 限制。
    full_split=True 才评价完整指定 split，不训练、不选参、不写 checkpoint。
    返回值明确记录评价角色、数据位置和 batch_limit。
    """
    repository = context if context is not None else require_repository_root()
    checkpoint_path = resolve_under_root(
        repository.root, checkpoint, allowed_root=RUNS_ROOT,
        field="evaluation.checkpoint", allow_absolute=True,
    )
    run = RunContext(
        root=repository.root, path=checkpoint_path.parent.parent,
        checkpoint_path=checkpoint_path,
    )
    datamodule = build_datamodule(cfg["data"], run=run)
    task = build_task(cfg["task"], model=build_model(cfg["model"]))
    # 评价只恢复模型/Task 状态，不恢复训练回调、优化器或训练循环。
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    task.load_state_dict(state["state_dict"])
    trainer_cfg = deepcopy(cfg["trainer"])
    if full_split:
        trainer_cfg[f"limit_{stage}_batches"] = 1.0
    trainer_cfg["enable_checkpointing"] = False
    bundle = build_trainer(
        trainer_cfg, runtime_cfg=cfg["runtime"], callbacks_cfg={}, run=run,
    )
    handler = {"val": bundle.trainer.validate, "test": bundle.trainer.test}[stage]
    results = handler(
        task, datamodule=datamodule, verbose=False,
    )
    require_not_interrupted(bundle.trainer)
    return {
        "checkpoint": str(checkpoint_path),
        "stage": stage,
        "dataset_root": str(datamodule.dataset_root),
        "batch_limit": trainer_cfg.get(f"limit_{stage}_batches", 1.0),
        "metrics": snapshot_metrics(results[0]),
    }


def summarize_baselines(
    experiment: Mapping[str, Any],
    *,
    stage: Literal["val", "test"] = "val",
    full_split: bool = False,
    context: RepositoryContext | None = None,
) -> list[dict[str, Any]]:
    """汇总 train-only 基线实验；失败/未执行项保留状态，不填零分。

    成功项从 job 保存的训练配置重建并评价 best checkpoint。
    不根据评价结果筛选模型，也不把不同 job 当作独立 seed 做统计推断。
    """
    repository = context if context is not None else require_repository_root()
    rows = []
    for job in experiment["jobs"]:
        row = {
            "name": job["name"], "status": job["status"], "stage": stage,
            "config_path": job["config_path"], "error": job.get("error"),
        }
        if job["status"] == "success":
            cfg = read_yaml(repository.root / job["config_path"])
            evaluation = evaluate_checkpoint(
                cfg, job["result"]["best_checkpoint"], stage=stage,
                full_split=full_split, context=repository,
            )
            row.update(
                seed=cfg["run"]["seed"],
                **{key: value for key, value in evaluation.items() if key != "metrics"},
            )
            row.update(
                {
                    name: evaluation["metrics"][f"{stage}/y/{name}"]
                    for name in ("mae", "mape", "mse", "rmse", "count")
                }
            )
        rows.append(row)
    return rows
