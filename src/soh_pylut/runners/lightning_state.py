"""将 Lightning 状态转换为普通数据快照。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor

from soh_pylut.runtime.results import CheckpointSelection


def _as_float(value: Any) -> float:
    """将标量指标转换为 Python float，不对向量隐式取平均。"""
    if isinstance(value, Tensor):
        return float(value.detach().cpu().item())

    return float(value)


def snapshot_metrics(
    metrics: Mapping[str, Any],
) -> dict[str, float]:
    """生成独立快照，不保留 Tensor 或原映射引用。"""
    return {
        str(name): _as_float(value)
        for name, value in metrics.items()
    }


def collect_selection(
    checkpoint: ModelCheckpoint | None,
) -> CheckpointSelection:
    """只读取明确指定的主选择 Callback。"""
    if checkpoint is None:
        return CheckpointSelection()

    best_score = (
        None
        if checkpoint.best_model_score is None
        else _as_float(checkpoint.best_model_score)
    )

    return CheckpointSelection(
        monitor=checkpoint.monitor,
        mode=checkpoint.mode,
        best_score=best_score,
        best_checkpoint=checkpoint.best_model_path or None,
        last_checkpoint=checkpoint.last_model_path or None,
    )


def require_best_checkpoint(
    selection: CheckpointSelection,
) -> str:
    """启用 best checkpoint 测试时，不允许退回当前内存权重。"""
    if selection.best_checkpoint is None:
        raise RuntimeError(
            "已启用 post_fit_test，但主选择 Callback "
            "没有产生 best checkpoint"
        )

    return selection.best_checkpoint


def require_not_interrupted(
    trainer: Trainer,
) -> None:
    """避免 Lightning 捕获中断并返回后，runner 继续生成成功结果。"""
    if trainer.interrupted:
        raise InterruptedError("训练或测试已中断")