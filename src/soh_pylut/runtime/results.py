"""训练结果的数据结构、组装与保存。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

from soh_pylut.runtime.context import RunContext
from soh_pylut.utils.io import write_yaml


@dataclass(frozen=True)
class CheckpointSelection:
    """主选择 Callback 在训练结束时的普通数据快照。"""

    monitor: str | None = None
    mode: str | None = None
    best_score: float | None = None
    best_checkpoint: str | None = None
    last_checkpoint: str | None = None


class SelectionSummary(TypedDict):
    monitor: str | None
    mode: str | None
    best_score: float | None


class TrainingMetrics(TypedDict):
    fit: dict[str, float]
    test: list[dict[str, float]]


class TrainResult(TypedDict):
    schema_version: Literal["train-result-v1"]
    status: Literal["success"]
    run_dir: str
    metrics: TrainingMetrics
    selection: SelectionSummary
    best_checkpoint: str | None
    last_checkpoint: str | None
    mlflow_run_id: str | None


def collect_training_result(
    *,
    run: RunContext,
    fit_metrics: Mapping[str, float],
    test_metrics: Sequence[Mapping[str, float]],
    selection: CheckpointSelection,
    mlflow_run_id: str | None,
) -> TrainResult:
    """组装成功结果，不读取训练组件，也不创建失败占位结果。"""
    return {
        "schema_version": "train-result-v1",
        "status": "success",
        "run_dir": str(run.path),
        "metrics": {
            "fit": dict(fit_metrics),
            "test": [
                dict(metrics)
                for metrics in test_metrics
            ],
        },
        "selection": {
            "monitor": selection.monitor,
            "mode": selection.mode,
            "best_score": selection.best_score,
        },
        "best_checkpoint": selection.best_checkpoint,
        "last_checkpoint": selection.last_checkpoint,
        "mlflow_run_id": mlflow_run_id,
    }


def save_training_result(
    result: TrainResult,
    run: RunContext,
) -> Path:
    """原子保存结果；写入异常直接向调用方传播。"""
    return write_yaml(
        run.path / "train_result.yaml",
        dict(result),
    )