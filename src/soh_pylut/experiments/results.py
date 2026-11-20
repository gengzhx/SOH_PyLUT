"""实验结果的数据结构、组装与保存。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, TypedDict

from soh_pylut.hpo.results import HpoResult
from soh_pylut.runtime.results import TrainResult
from soh_pylut.utils.io import write_yaml


JobType = Literal["train", "hpo", "compress"]

JobStatus = Literal[
    "pending",
    "running",
    "success",
    "failed",
    "interrupted",
]

ExperimentStatus = Literal[
    "running",
    "success",
    "failed",
    "interrupted",
]


class ExperimentError(TypedDict):
    type: str
    message: str
    traceback_path: str


class ExperimentJobResult(TypedDict):
    index: int
    name: str
    type: JobType
    config_name: str
    overrides: list[str]
    status: JobStatus
    started_at: str | None
    finished_at: str | None
    config_path: str | None
    result: TrainResult | HpoResult | dict[str, Any] | None
    error: ExperimentError | None


class ExperimentCounts(TypedDict):
    total: int
    pending: int
    running: int
    success: int
    failed: int
    interrupted: int


class ExperimentResult(TypedDict):
    schema_version: Literal["experiment-result-v1"]
    status: ExperimentStatus
    name: str
    output_dir: str
    started_at: str
    finished_at: str | None
    counts: ExperimentCounts
    jobs: list[ExperimentJobResult]
    error: ExperimentError | None


def create_job_records(
    jobs: Sequence[Mapping[str, Any]],
) -> list[ExperimentJobResult]:
    """根据任务配置创建独立的初始结果记录，不执行任务或文件操作。"""
    records: list[ExperimentJobResult] = []

    for index, job in enumerate(jobs):
        records.append(
            {
                "index": index,
                "name": job.get("name", f"job-{index:03d}"),
                "type": job["type"],
                "config_name": job["config_name"],
                "overrides": list(job.get("overrides", [])),
                "status": "pending",
                "started_at": None,
                "finished_at": None,
                "config_path": None,
                "result": None,
                "error": None,
            }
        )

    return records


def collect_experiment_result(
    *,
    name: str,
    output_dir: Path,
    started_at: str,
    finished_at: str | None,
    status: ExperimentStatus,
    jobs: Sequence[ExperimentJobResult],
    error: ExperimentError | None = None,
) -> ExperimentResult:
    """消费普通任务记录，返回包含状态计数的独立实验结果快照。"""
    job_snapshots = deepcopy(list(jobs))
    states = Counter(job["status"] for job in job_snapshots)

    return {
        "schema_version": "experiment-result-v1",
        "status": status,
        "name": name,
        "output_dir": str(output_dir),
        "started_at": started_at,
        "finished_at": finished_at,
        "counts": {
            "total": len(job_snapshots),
            "pending": states["pending"],
            "running": states["running"],
            "success": states["success"],
            "failed": states["failed"],
            "interrupted": states["interrupted"],
        },
        "jobs": job_snapshots,
        "error": deepcopy(error),
    }


def save_experiment_result(
    result: ExperimentResult,
    output_dir: Path,
) -> Path:
    """将实验结果原子保存为 YAML，返回结果文件路径。"""
    return write_yaml(
        output_dir / "experiment_result.yaml",
        dict(result),
    )