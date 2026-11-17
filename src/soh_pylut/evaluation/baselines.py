"""通过原 Task 重算最佳模型指标，不使用 fit 结束时的指标代替。"""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from lightning.pytorch import Callback

from soh_pylut.runners.components import build_datamodule, build_model, build_task
from soh_pylut.runners.lightning_state import require_not_interrupted, snapshot_metrics
from soh_pylut.runners.trainer_factory import build_trainer
from soh_pylut.runtime.context import (
    RepositoryContext, RunContext, require_repository_root,
)
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.io import read_yaml


class SOHTrajectoryCollector(Callback):
    """在原 Task 的评价路径中收集 pair 两端，用于完整的逐电池离线评价。"""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[dict[str, np.ndarray]] = []

    def _collect(self, task, batch) -> None:
        count = len(batch["x1"])
        # 物理模型评价只调用解网络；不计算 PDE，也不改变 Task 的指标状态。
        prediction = task({"x1": torch.cat((batch["x1"], batch["x2"]))})["y"]
        self.parts.append({
            "battery_index": torch.cat(
                (batch["battery_index"], batch["battery_index"])
            ).detach().cpu().numpy(),
            "cycle_index": torch.cat(
                (batch["cycle_index1"], batch["cycle_index2"])
            ).detach().cpu().numpy(),
            "y_true": torch.cat((batch["y1"], batch["y2"])).detach().cpu().numpy().reshape(-1),
            "y_pred": prediction.detach().cpu().numpy().reshape(-1),
            "in_regression": np.concatenate((
                np.ones(count, dtype=bool), np.zeros(count, dtype=bool),
            )),
        })

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0,
    ) -> None:
        if not trainer.sanity_checking:
            self._collect(pl_module, batch)

    def on_test_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0,
    ) -> None:
        self._collect(pl_module, batch)

    def trajectories(self) -> dict[str, np.ndarray]:
        """按电池和循环排序去重；重复端点优先保留 x1，末端 x2 只用于轨迹。"""
        arrays = {
            key: np.concatenate([part[key] for part in self.parts])
            for key in self.parts[0]
        }
        order = np.lexsort((
            ~arrays["in_regression"], arrays["cycle_index"], arrays["battery_index"],
        ))
        keys = np.column_stack((
            arrays["battery_index"][order], arrays["cycle_index"][order],
        ))
        keep = np.concatenate(([True], np.any(keys[1:] != keys[:-1], axis=1)))
        return {key: values[order[keep]] for key, values in arrays.items()}


def evaluate_checkpoint(
    cfg: Mapping[str, Any],
    checkpoint: str | Path,
    *,
    stage: Literal["val", "test"] = "val",
    full_split: bool = False,
    collect_trajectories: bool = False,
    context: RepositoryContext | None = None,
) -> dict[str, Any]:
    """重建组件并加载 checkpoint，返回预测误差和实际样本数。

    cfg 是该训练的已解析配置；默认保留原配置的 batch 限制。
    full_split=True 才评价完整指定 split，不训练、不选参、不写 checkpoint。
    返回值明确记录评价角色、数据位置和 batch_limit。collect_trajectories=True
    时另返回 NumPy 轨迹数组，要求该数据版本提供 battery_index。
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
    collector = SOHTrajectoryCollector() if collect_trajectories else None
    bundle = build_trainer(
        trainer_cfg, runtime_cfg=cfg["runtime"], callbacks_cfg={}, run=run,
        callbacks=() if collector is None else (collector,),
    )
    handler = {"val": bundle.trainer.validate, "test": bundle.trainer.test}[stage]
    results = handler(
        task, datamodule=datamodule, verbose=False,
    )
    require_not_interrupted(bundle.trainer)
    result = {
        "checkpoint": str(checkpoint_path),
        "stage": stage,
        "dataset_root": str(datamodule.dataset_root),
        "batch_limit": trainer_cfg.get(f"limit_{stage}_batches", 1.0),
        "metrics": snapshot_metrics(results[0]),
    }
    if collector is not None:
        result["trajectories"] = collector.trajectories()
    return result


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
