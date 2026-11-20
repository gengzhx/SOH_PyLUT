"""模型与 checkpoint 的无状态评价原语及双端点轨迹收集器。"""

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


def merge_trajectory_parts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """合并双端点预测；按电池/循环去重，优先 x1，最后一个 x2 仅补齐轨迹。"""
    arrays = {
        key: np.concatenate([part[key] for part in parts]) for key in parts[0]
    }
    order = np.lexsort((
        ~arrays["in_regression"], arrays["cycle_index"], arrays["battery_index"],
    ))
    keys = np.column_stack((
        arrays["battery_index"][order], arrays["cycle_index"][order],
    ))
    keep = np.concatenate(([True], np.any(keys[1:] != keys[:-1], axis=1)))
    return {key: values[order[keep]] for key, values in arrays.items()}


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
        return merge_trajectory_parts(self.parts)


def evaluate_task(
    task,
    datamodule,
    *,
    trainer_cfg: Mapping[str, Any],
    runtime_cfg: Mapping[str, Any],
    run: RunContext,
    stage: Literal["val", "test"] = "val",
    full_split: bool = False,
    collect_trajectories: bool = False,
) -> dict[str, Any]:
    """在已构造的 Task 与 DataModule 上执行 val/test 评价，不训练也不写 checkpoint。"""
    resolved_trainer = deepcopy(dict(trainer_cfg))
    if full_split:
        resolved_trainer[f"limit_{stage}_batches"] = 1.0
    resolved_trainer["enable_checkpointing"] = False
    collector = SOHTrajectoryCollector() if collect_trajectories else None
    bundle = build_trainer(
        resolved_trainer, runtime_cfg=dict(runtime_cfg), callbacks_cfg={}, run=run,
        callbacks=() if collector is None else (collector,),
    )
    handler = {"val": bundle.trainer.validate, "test": bundle.trainer.test}[stage]
    results = handler(task, datamodule=datamodule, verbose=False)
    require_not_interrupted(bundle.trainer)
    result: dict[str, Any] = {
        "stage": stage,
        "dataset_root": str(datamodule.dataset_root),
        "batch_limit": resolved_trainer.get(f"limit_{stage}_batches", 1.0),
        "metrics": snapshot_metrics(results[0]),
    }
    if collector is not None:
        result["trajectories"] = collector.trajectories()
    return result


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
    task = build_task(cfg["task"], model=build_model(cfg["model"], run=run))
    # 评价只恢复模型/Task 状态，不恢复训练回调、优化器或训练循环。
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    task.load_state_dict(state["state_dict"])
    result = evaluate_task(
        task,
        datamodule,
        trainer_cfg=cfg["trainer"],
        runtime_cfg=cfg["runtime"],
        run=run,
        stage=stage,
        full_split=full_split,
        collect_trajectories=collect_trajectories,
    )
    return {"checkpoint": str(checkpoint_path), **result}
