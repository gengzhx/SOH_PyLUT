"""按顺序执行训练与 HPO 任务，并保存实验结果。"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
import traceback
from typing import Any
from uuid import uuid4

from soh_pylut.experiments.results import (
    ExperimentError,
    ExperimentJobResult,
    ExperimentResult,
    collect_experiment_result,
    create_job_records,
    save_experiment_result,
)
from soh_pylut.runners.hpo import run_hpo
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import (
    RepositoryContext,
    require_repository_root,
)
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import now_iso, write_yaml


def _save_progress(state: ExperimentResult) -> ExperimentResult:
    """根据当前状态生成独立快照，更新计数并保存结果。"""
    output_dir = Path(state["output_dir"])

    snapshot = collect_experiment_result(
        name=state["name"],
        output_dir=output_dir,
        started_at=state["started_at"],
        finished_at=state["finished_at"],
        status=state["status"],
        jobs=state["jobs"],
        error=state["error"],
    )

    state["counts"] = snapshot["counts"]
    save_experiment_result(snapshot, output_dir)

    return snapshot


def _save_error(
    error: BaseException,
    path: Path,
) -> ExperimentError:
    """保存完整异常链，并返回可序列化的异常摘要。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(traceback.format_exception(error)),
        encoding="utf-8",
    )

    return {
        "type": type(error).__name__,
        "message": str(error),
        "traceback_path": str(path),
    }


def _handle_job_error(
    job: ExperimentJobResult,
    error: Exception,
    job_dir: Path,
    on_error: str,
) -> None:
    """记录普通任务失败；仅 continue 策略允许正常返回。"""
    if isinstance(error, InterruptedError):
        raise error

    job["status"] = "failed"
    job["finished_at"] = now_iso()

    try:
        job["error"] = _save_error(error, job_dir / "error.log")
    except Exception as recording_error:
        raise error from recording_error

    if on_error != "continue":
        raise error


def _run_job(
    job: ExperimentJobResult,
    repository: RepositoryContext,
    job_dir: Path,
    on_error: str,
) -> None:
    """组合独立配置、保存快照并调用对应 runner，更新任务记录。"""

    # 配置组合失败属于任务失败，可以按策略继续。
    try:
        job_cfg = to_plain_dict(
            compose_config(
                repository.root / "configs",
                config_name=job["config_name"],
                overrides=job["overrides"],
            )
        )
    except Exception as error:
        _handle_job_error(job, error, job_dir, on_error)
        return

    # 实验记录写入失败必须停止，因此放在任务异常处理之外。
    config_path = write_yaml(
        job_dir / "config.yaml",
        deepcopy(job_cfg),
    )
    job["config_path"] = str(config_path)

    try:
        handler = {
            "train": run_train,
            "hpo": run_hpo,
        }[job["type"]]

        result = handler(job_cfg, context=repository)

    except Exception as error:
        _handle_job_error(job, error, job_dir, on_error)
        return

    job["result"] = deepcopy(result)
    job["status"] = "success"
    job["finished_at"] = now_iso()


def _finish_with_error(
    state: ExperimentResult,
    current_job: ExperimentJobResult | None,
    error: BaseException,
) -> None:
    """记录实验失败或中断；记录错误通过异常链暴露。"""
    interrupted = isinstance(
        error,
        (KeyboardInterrupt, SystemExit, InterruptedError),
    )
    status = "interrupted" if interrupted else "failed"
    output_dir = Path(state["output_dir"])

    state["status"] = status
    state["finished_at"] = now_iso()

    try:
        if (
            current_job is not None
            and current_job["status"] == "running"
        ):
            current_job["status"] = status
            current_job["finished_at"] = state["finished_at"]
            current_job["error"] = _save_error(
                error,
                output_dir
                / "jobs"
                / f"{current_job['index']:03d}"
                / "error.log",
            )

        state["error"] = _save_error(
            error,
            output_dir / "error.log",
        )
        _save_progress(state)

    except Exception as recording_error:
        raise error from recording_error


def run_experiment(
    cfg: dict[str, Any],
    context: RepositoryContext | None = None,
) -> ExperimentResult:
    """按顺序执行实验任务，并返回可序列化的实验结果。

    Args:
        cfg:
            已组合和解析的实验配置，包含 experiment 节点。
        context:
            仓库位置与路径策略；未提供时要求从仓库根目录调用。

    Returns:
        实验结果。continue 策略下，部分任务失败时返回 failed 状态。

    Raises:
        默认在任务失败后记录并抛出原异常。
        用户中断或实验记录写入失败始终停止执行。
    """
    repository = (
        context
        if context is not None
        else require_repository_root()
    )#
    settings = deepcopy(cfg["experiment"])
    on_error = settings.get("on_error", "raise")

    # 1. 准备本次实验的独立记录目录。
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    experiment_id = f"{timestamp}-{uuid4().hex[:8]}"

    output_dir = resolve_under_root(
        repository.root,
        (
            Path(settings.get("output_dir", "runs/experiments"))
            / settings["name"]
            / experiment_id
        ),
        allowed_root=RUNS_ROOT,
        field="experiment.output_dir",
        allow_absolute=repository.allow_absolute_paths,
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    # 2. 创建实验与任务的初始状态。
    state = collect_experiment_result(
        name=settings["name"],
        output_dir=output_dir,
        started_at=now_iso(),
        finished_at=None,
        status="running",
        jobs=create_job_records(settings["jobs"]),
    )
    current_job: ExperimentJobResult | None = None

    try:
        write_yaml(
            output_dir / "experiment_config.yaml",
            deepcopy(cfg),
        )
        _save_progress(state)

        # 3. 按配置顺序执行任务，在任务开始和结束时保存状态。
        for job in state["jobs"]:
            current_job = job
            job["status"] = "running"
            job["started_at"] = now_iso()
            _save_progress(state)

            job_dir = output_dir / "jobs" / f"{job['index']:03d}"
            _run_job(job, repository, job_dir, on_error)

            _save_progress(state)
            current_job = None #

        # 4. 汇总整组任务的最终状态。
        has_failure = any(
            job["status"] == "failed"
            for job in state["jobs"]
        )
        state["status"] = "failed" if has_failure else "success"
        state["finished_at"] = now_iso()

        return _save_progress(state)

    except BaseException as error:
        _finish_with_error(state, current_job, error)
        raise