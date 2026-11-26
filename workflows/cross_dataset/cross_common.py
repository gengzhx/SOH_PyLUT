"""多数据集后校准鲁棒性验证工作流共用工具：目录快照、CLI 解析、资产索引与阶段执行。"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import yaml

from soh_pylut.compression.artifacts import export_calibrated_asset
from soh_pylut.evaluation.postcalibration import evaluate_postcalibration_assets
from soh_pylut.runners.matrix import run_matrix
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_yaml


def prepare_workflow_dir(
    cfg: Mapping[str, Any],
    repository: RepositoryContext,
    resume_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """创建工作流运行目录并保存 config.yaml 快照；续跑时直接读取原快照。"""
    if resume_dir is not None:
        output = resolve_path(repository.root, resume_dir)
        return output, read_yaml(output / "config.yaml")

    workflow = cfg["workflow"]
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{timestamp}-{uuid4().hex[:8]}"
    output = resolve_path(
        repository.root,
        Path(workflow["output_dir"]) / workflow["name"] / run_id,
    )
    output.mkdir(parents=True, exist_ok=False)
    write_yaml(output / "config.yaml", deepcopy(dict(cfg)))
    return output, deepcopy(dict(cfg))


def run_workflow_cli(
    runner: Callable[..., dict[str, Any]],
    *,
    default_config_name: str,
    description: str,
) -> None:
    """统一解析 --config-name / --resume / Hydra 覆盖项并打印 YAML 结果。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config-name", default=default_config_name)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repository = require_repository_root()
    cfg: dict[str, Any] = {}
    if args.resume is None:
        cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=args.config_name,
            overrides=args.overrides,
        ))

    result = runner(cfg, context=repository, resume_dir=args.resume)
    print(yaml.safe_dump(result, sort_keys=False), end="")


def load_compression_items(
    index_path: str | Path,
    repository: RepositoryContext,
    *,
    tags: Sequence[str] | None = None,
    include_float: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """从 compressed_models.yaml 构造后校准矩阵 items 与未校准对照模型列表。"""
    resolved_index = resolve_path(repository.root, index_path)
    entries = read_yaml(resolved_index)["models"]
    selected_tags = set(tags) if tags is not None else None

    matrix_items: list[dict[str, Any]] = []
    baseline_models: list[dict[str, Any]] = []

    for entry in entries:
        tag = entry["tag"]
        bitwidth = entry["bitwidth"]
        if selected_tags is not None and tag not in selected_tags:
            continue

        asset = str(resolve_path(repository.root, entry["asset"]))
        if bitwidth is None:
            if include_float:
                baseline_models.append({
                    "id": f"float_{tag}",
                    "stage": "compression",
                    "source_tag": tag,
                    "method": "float_lut",
                    "retention": entry["retention"],
                    "resolution": entry["resolution"],
                    "bitwidth": None,
                    "train_battery_count": None,
                    "label_fraction": None,
                    "seed": None,
                    "asset": asset,
                    "run_dir": entry.get("run_dir"),
                    "checkpoint": None,
                })
            continue

        matrix_items.append({
            "id": tag,
            "overrides": [f"model.asset_path={asset}"],
            "metadata": {
                "source_tag": tag,
                "retention": entry["retention"],
                "resolution": entry["resolution"],
                "bitwidth": bitwidth,
                "source_asset": asset,
            },
        })
        baseline_models.append({
            "id": f"uncalibrated_{tag}",
            "stage": "compression",
            "source_tag": tag,
            "method": "none",
            "retention": entry["retention"],
            "resolution": entry["resolution"],
            "bitwidth": bitwidth,
            "train_battery_count": None,
            "label_fraction": None,
            "seed": None,
            "asset": asset,
            "run_dir": entry.get("run_dir"),
            "checkpoint": None,
        })

    if not matrix_items and not baseline_models:
        raise ValueError(f"no matching models found in compression index: {resolved_index}")
    return matrix_items, baseline_models


def make_asset_exporter():
    """返回矩阵产物导出回调：从 best.ckpt 固化单文件量化/紧凑 asset.pt。"""

    def _export(job: dict[str, Any], params: dict[str, Any], job_dir: Path) -> Path:
        target = job_dir / "asset.pt"
        if target.is_file():
            return target
        checkpoint = job["result"]["best_checkpoint"]
        return export_calibrated_asset(params["source_asset"], checkpoint, target)

    return _export


def records_to_models(
    records: Sequence[Mapping[str, Any]],
    *,
    stage: str,
) -> list[dict[str, Any]]:
    """将 matrix_result.records 转换为标准评估模型列表。"""
    models: list[dict[str, Any]] = []
    for record in records:
        if record["status"] != "success" or record["artifact"] is None:
            continue
        params = record["params"]
        models.append({
            "id": record["name"],
            "stage": stage,
            "source_tag": params["source_tag"],
            "method": params["task.method"],
            "retention": params["retention"],
            "resolution": params["resolution"],
            "bitwidth": params["bitwidth"],
            "train_battery_count": params.get("data.train_battery_count"),
            "label_fraction": params.get("data.label_fraction"),
            "seed": params.get("run.seed"),
            "asset": record["artifact"],
            "run_dir": record["run_dir"],
            "checkpoint": record["checkpoint"],
        })
    return models


def run_postcalibration_stage(
    cfg: Mapping[str, Any],
    *,
    repository: RepositoryContext,
    output: Path,
    stage: str,
    tags: Sequence[str] | None = None,
    include_float: bool = False,
) -> dict[str, Any]:
    """筛选压缩资产 → run_matrix 批量后校准 → 保存索引 → 阶段内 Val/Test 统计。"""
    matrix_items, baseline_models = load_compression_items(
        cfg["compression_index"],
        repository,
        tags=tags,
        include_float=include_float,
    )

    index_path = output / "calibrated_models.yaml"
    if index_path.is_file():
        calibrated_models = read_yaml(index_path)["models"]
    else:
        matrix_spec = cfg["matrix"]
        matrix_cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=matrix_spec["config_name"],
            overrides=matrix_spec.get("overrides", []),
        ))["matrix"]
        dataset_root = str(resolve_path(repository.root, cfg["dataset_root"]))
        matrix_cfg["items"] = matrix_items
        matrix_cfg["fixed_overrides"] = [
            *matrix_cfg.get("fixed_overrides", []),
            f"data.dataset_root={dataset_root}",
        ]

        matrix_res = run_matrix(
            matrix_cfg,
            context=repository,
            resume_dir=output / "matrix",
            artifact_exporter=make_asset_exporter(),
        )
        calibrated_models = records_to_models(matrix_res["records"], stage=stage)
        write_yaml(
            index_path,
            {
                "dataset": cfg.get("dataset"),
                "stage": stage,
                "models": calibrated_models,
            },
        )

    eval_cfg = cfg["evaluation"]
    eval_summary: dict[str, Any] = {}
    if eval_cfg.get("enabled", True):
        eval_summary = evaluate_postcalibration_assets(
            [*baseline_models, *calibrated_models],
            resolve_path(repository.root, cfg["dataset_root"]),
            output / "evaluation",
            splits=eval_cfg["splits"],
            device=eval_cfg["device"],
            batch_size=eval_cfg["batch_size"],
            oracle_samples=eval_cfg["oracle_samples"],
            max_pairs=eval_cfg.get("max_pairs"),
        )

    return {
        "status": "success",
        "dataset": cfg.get("dataset"),
        "stage": stage,
        "output_dir": str(output),
        "calibrated_count": len(calibrated_models),
        "calibrated_index": str(index_path),
        "evaluation": eval_summary,
    }
