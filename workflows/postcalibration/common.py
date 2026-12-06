"""后校准工作流共用逻辑：目录快照、量化 LUT 资产筛选、资产固化导出与阶段评估。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.compression.artifacts import export_calibrated_asset
from soh_pylut.evaluation.postcalibration import (
    evaluate_postcalibration_assets,
    infer_physics_condition,
)
from soh_pylut.runners.postcalibration_batch import run_postcalibration_matrix
from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_yaml
from workflows._common import prepare_workflow_dir


def load_compression_items(
    index_path: str | Path,
    repository: RepositoryContext,
    *,
    tags: Sequence[str] | None = None,
    include_float: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """从 compressed_models.yaml 筛选量化 LUT（105 配置）为矩阵 items，并构造未校准对照列表。"""
    resolved_index = resolve_path(repository.root, index_path)
    entries = read_yaml(resolved_index)["models"]
    selected_tags = set(tags) if tags is not None else None

    matrix_items: list[dict[str, Any]] = []
    baseline_models: list[dict[str, Any]] = []

    for entry in entries:
        tag = entry["tag"]
        resolution = entry.get("resolution")
        bitwidth = entry.get("bitwidth")
        if resolution is None:
            continue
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
                    "resolution": resolution,
                    "bitwidth": None,
                    "train_battery_count": None,
                    "label_fraction": None,
                    "physics_scale": None,
                    "shuffle_physics": False,
                    "physics_condition": "float_lut",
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
                "resolution": resolution,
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
            "resolution": resolution,
            "bitwidth": bitwidth,
            "train_battery_count": None,
            "label_fraction": None,
            "physics_scale": None,
            "shuffle_physics": False,
            "physics_condition": "none",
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
        method = params["task.method"]
        physics_scale = params.get("task.physics_scale", 1.0)
        shuffle_physics = bool(params.get("data.shuffle_physics", False))
        models.append({
            "id": record["name"],
            "stage": stage,
            "source_tag": params["source_tag"],
            "method": method,
            "retention": params["retention"],
            "resolution": params["resolution"],
            "bitwidth": params["bitwidth"],
            "train_battery_count": params.get("data.train_battery_count"),
            "label_fraction": params.get("data.label_fraction"),
            "physics_scale": physics_scale,
            "shuffle_physics": shuffle_physics,
            "physics_condition": infer_physics_condition({
                "method": method,
                "physics_scale": physics_scale,
                "shuffle_physics": shuffle_physics,
            }),
            "seed": params.get("run.seed"),
            "asset": record["artifact"],
            "run_dir": record["run_dir"],
            "checkpoint": record["checkpoint"],
        })
    return models


def run_stage_matrix_and_eval(
    cfg: Mapping[str, Any],
    *,
    repository: RepositoryContext,
    output: Path,
    stage: str,
    tags: Sequence[str] | None = None,
    include_float: bool = False,
) -> dict[str, Any]:
    """公共阶段执行：筛选压缩资产 → run_matrix 批量后校准 → 保存索引 → 阶段内统计。"""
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

        matrix_res = run_postcalibration_matrix(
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
    eval_summary = {}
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
