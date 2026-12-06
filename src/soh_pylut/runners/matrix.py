"""通用实验矩阵运行器：展开配置、复用 run_experiment 执行与续跑、导出并汇总产物。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from soh_pylut.experiments.matrix import (
    collect_matrix_records,
    expand_matrix_jobs,
    save_matrix_result,
)
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.io import read_yaml, write_yaml

ArtifactExporter = Callable[[dict[str, Any], dict[str, Any], Path], str | Path | None]


def run_matrix(
    cfg: Mapping[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
    artifact_exporter: ArtifactExporter | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """执行参数矩阵任务，返回包含参数、运行目录与产物路径的结构化结果。

    Args:
        cfg: 矩阵配置字典（含 name、config_name、可选 items/grids/fixed_overrides 等）。
        context: 仓库上下文；省略时从当前工作目录解析仓库根目录。
        resume_dir: 可选固定目录；若其中已有 matrix_specs.yaml 与 experiment_result.yaml，
            则直接从断点继续执行未完成任务。
        artifact_exporter: 可选产物导出回调，签名为 (job, params, job_dir) -> artifact_path。
        show_progress: 是否显示 job 级 tqdm 进度条。
    """
    repository = context if context is not None else require_repository_root()
    settings = cfg["matrix"] if "matrix" in cfg else cfg
    name = settings["name"]

    if resume_dir is not None:
        output_dir = resolve_path(repository.root, resume_dir)
    else:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        matrix_id = f"{timestamp}-{uuid4().hex[:8]}"
        base_dir = Path(settings.get("output_dir", "runs/matrices"))
        output_dir = resolve_path(repository.root, base_dir / name / matrix_id)

    specs_file = output_dir / "matrix_specs.yaml"
    if resume_dir is not None and specs_file.is_file():
        specs = read_yaml(specs_file)
        jobs = specs["jobs"]
        param_records = specs["param_records"]
        on_error = specs.get("on_error", "raise")
        spec_workers = int(specs.get("max_workers", 1))
        cfg_workers = int(settings.get("max_workers", 1))
        max_workers = cfg_workers if cfg_workers != 1 else spec_workers
        name = specs.get("name", name)
    else:
        jobs, param_records = expand_matrix_jobs(settings)
        on_error = settings.get("on_error", "raise")
        max_workers = int(settings.get("max_workers", 1))
        output_dir.mkdir(parents=True, exist_ok=resume_dir is not None)
        write_yaml(output_dir / "matrix_config.yaml", deepcopy(dict(settings)))
        write_yaml(specs_file, {
            "name": name,
            "on_error": on_error,
            "max_workers": max_workers,
            "jobs": jobs,
            "param_records": param_records,
        })

    experiment_cfg = {
        "experiment": {
            "name": name,
            "output_dir": str(output_dir),
            "on_error": on_error,
            "max_workers": max_workers,
            "jobs": jobs,
        }
    }

    exp_result = run_experiment(
        experiment_cfg,
        context=repository,
        resume_dir=output_dir,
        show_progress=show_progress,
    )

    artifacts: list[str | Path | None] = []
    for job, params in zip(exp_result["jobs"], param_records):
        if job["status"] == "success" and artifact_exporter is not None:
            job_dir = output_dir / "jobs" / f"{job['index']:03d}"
            artifacts.append(artifact_exporter(job, params, job_dir))
        else:
            result = job.get("result") or {}
            artifacts.append(result.get("asset"))

    records = collect_matrix_records(exp_result, param_records, artifacts=artifacts)
    matrix_result = {
        "schema_version": "matrix-result-v1",
        "status": exp_result["status"],
        "name": name,
        "output_dir": str(output_dir),
        "counts": exp_result["counts"],
        "records": records,
    }
    save_matrix_result(matrix_result, output_dir)
    return matrix_result