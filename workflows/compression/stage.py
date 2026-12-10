"""通用模型压缩工作流阶段实现：单因素梯度 + M×R×B 联合网格压缩与统一评估。"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from soh_pylut.compression.artifacts import export_calibrated_asset, load_model_asset
from soh_pylut.compression.cost import representation_cost, tensor_bytes
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.evaluation.compression import evaluate_solution
from soh_pylut.evaluation.evaluator import merge_trajectory_parts
from soh_pylut.evaluation.postcalibration import METRICS
from soh_pylut.evaluation.trajectory import (
    summarize_trajectories_by_battery,
    summarize_trajectory_dynamics,
)
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.components import build_model
from soh_pylut.runners.compress import run_compress
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runners.matrix import run_matrix
from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml
from workflows._common import format_compression_tag, prepare_workflow_dir


def prepare_compression(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    resume_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """创建工作流输出目录并保存配置快照；续跑时直接读取原快照。"""
    return prepare_workflow_dir(cfg, repository, resume_dir)


def resolve_source_checkpoint(
    compress_cfg: Mapping[str, Any],
    repository: RepositoryContext,
) -> Path:
    """解析待压缩源 checkpoint（优先显式 source_checkpoint，其次 trained_model_index）。"""
    if compress_cfg.get("trained_model_index"):
        index = read_yaml(resolve_path(repository.root, compress_cfg["trained_model_index"]))
        ckpt = index.get("pikan_seed0_checkpoint") or index.get("best_checkpoint")
        if ckpt:
            return resolve_path(repository.root, ckpt)
    if compress_cfg.get("source_checkpoint"):
        return resolve_path(repository.root, compress_cfg["source_checkpoint"])
    raise ValueError("set either compress.source_checkpoint or compress.trained_model_index")


def _collect_pruned_retentions(grids: list[dict[str, Any]]) -> list[float]:
    retentions: set[float] = set()
    for block in grids:
        comp = block.get("compression") or {}
        raw = comp.get("retention_percentage", [])
        vals = raw if isinstance(raw, (list, tuple)) else [raw]
        for v in vals:
            if v is not None and float(v) < 100.0:
                retentions.add(float(v))
    return sorted(retentions)


def _prepare_finetuned_compact_assets(
    retentions: list[float],
    *,
    checkpoint: Path,
    pf_cfg: Mapping[str, Any],
    device: str,
    repository: RepositoryContext,
    output: Path,
) -> tuple[dict[float, str], str]:
    """对 M < 100% 先剪枝为 CompactKAN，再用 single_pruned 在连续域微调后导出自包含资产。"""
    source_cfg = read_yaml(checkpoint.parent.parent / "config.yaml")
    raw_root = source_cfg["data"]["dataset_root"]
    dataset_root = str(resolve_path(repository.root, raw_root))
    init_dir = output / "prune_init"
    finetuned_dir = output / "prune_finetuned"
    init_dir.mkdir(parents=True, exist_ok=True)
    finetuned_dir.mkdir(parents=True, exist_ok=True)

    finetuned_assets: dict[float, str] = {}
    jobs: list[dict[str, Any]] = []
    job_meta: list[tuple[float, Path, Path]] = []

    existing_map = pf_cfg.get("existing_assets") or {}

    for ret in retentions:
        tag = f"M{ret:g}"
        existing_raw = (
            existing_map.get(tag)
            or existing_map.get(tag.replace(".", "_"))
            or existing_map.get(f"{ret:g}")
            or existing_map.get(str(ret))
            or existing_map.get(ret)
        )
        if existing_raw:
            existing_path = resolve_path(repository.root, existing_raw)
            if not existing_path.is_file():
                raise FileNotFoundError(existing_path)
            finetuned_assets[ret] = str(existing_path)
            continue
        init_asset = init_dir / f"{tag}.pt"
        ft_asset = finetuned_dir / f"{tag}.pt"
        if ft_asset.is_file():
            finetuned_assets[ret] = str(ft_asset)
            continue
        if not init_asset.is_file():
            comp_cfg = to_plain_dict(compose_config(
                repository.root / "configs",
                config_name="compress",
                overrides=[
                    f"run.path={output / 'prune_init_runs'}",
                    f"run.experiment=prune_{tag}",
                    f"source.checkpoint={checkpoint}",
                    f"compression.retention_percentage={ret}",
                    "compression.resolution=null",
                    "compression.quantization_bit=null",
                    f"compression.device={device}",
                ],
            ))
            res = run_compress(comp_cfg, context=repository)
            shutil.copy2(res["asset"], init_asset)
        jobs.append({
            "name": f"finetune_{tag}",
            "type": "train",
            "config_name": str(pf_cfg.get("config_name", "postcalibration/single_pruned")),
            "overrides": [
                f"model.asset_path={init_asset}",
                f"data.dataset_root={dataset_root}",
                f"run.seed={int(pf_cfg.get('seed', 0))}",
                "execution.post_fit_test=false",
                f"run.path={output / 'prune_finetune_runs'}",
                f"run.experiment=finetune_{tag}",
                *[str(o) for o in (pf_cfg.get("overrides") or [])],
            ],
        })
        job_meta.append((ret, init_asset, ft_asset))

    if jobs:
        exp_res = run_experiment(
            {
                "experiment": {
                    "name": "prune_compact_finetune",
                    "on_error": "raise",
                    "jobs": jobs,
                }
            },
            context=repository,
            resume_dir=output / "prune_finetune",
            show_progress=True,
        )
        if exp_res["status"] != "success":
            raise RuntimeError(f"剪枝连续微调失败：{exp_res.get('error')}")
        for (ret, init_asset, ft_asset), job_rec in zip(job_meta, exp_res["jobs"]):
            if not ft_asset.is_file():
                export_calibrated_asset(
                    init_asset,
                    job_rec["result"]["best_checkpoint"],
                    ft_asset,
                )
            finetuned_assets[ret] = str(ft_asset)

    return finetuned_assets, dataset_root


def _rewrite_grids_for_finetuned(
    grids: list[dict[str, Any]],
    *,
    checkpoint: Path,
    finetuned_assets: Mapping[float, str],
    dataset_root: str,
) -> list[dict[str, Any]]:
    rewritten: list[dict[str, Any]] = []
    for block in grids:
        comp = block.get("compression") or {}
        raw = comp.get("retention_percentage", [None])
        vals = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        for ret in vals:
            sub = deepcopy(block)
            sub.setdefault("compression", {})["retention_percentage"] = [ret]
            if ret is not None and float(ret) < 100.0:
                sub["source"] = {
                    "checkpoint": [None],
                    "asset": [finetuned_assets[float(ret)]],
                    "dataset_root": [dataset_root],
                }
            else:
                sub["source"] = {
                    "checkpoint": [str(checkpoint)],
                    "asset": [None],
                    "dataset_root": [None],
                }
            rewritten.append(sub)
    return rewritten


def run_compression_grid_stage(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    output: Path,
    *,
    dataset: str | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """阶段一：加载具名压缩矩阵配置并交由 run_matrix 执行，汇总产出资产清单。"""
    checkpoint = resolve_source_checkpoint(cfg, repository)
    index_path = output / "compressed_models.yaml"
    if index_path.is_file():
        return read_yaml(index_path)["models"], checkpoint

    matrix_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name=cfg["matrix_config"],
        overrides=cfg.get("overrides", []),
    ))["matrix"]

    pf_cfg = cfg.get("prune_finetune") or {}
    finetuned_assets: dict[float, str] = {}
    if pf_cfg.get("enabled", False):
        retentions = _collect_pruned_retentions(matrix_cfg.get("grids") or [])
        if retentions:
            finetuned_assets, dataset_root = _prepare_finetuned_compact_assets(
                retentions,
                checkpoint=checkpoint,
                pf_cfg=pf_cfg,
                device=str(cfg["device"]),
                repository=repository,
                output=output,
            )
            matrix_cfg["grids"] = _rewrite_grids_for_finetuned(
                matrix_cfg["grids"],
                checkpoint=checkpoint,
                finetuned_assets=finetuned_assets,
                dataset_root=dataset_root,
            )
            matrix_cfg["fixed_overrides"] = [
                item
                for item in matrix_cfg.get("fixed_overrides", [])
                if not str(item).startswith("source.")
            ]
        else:
            matrix_cfg["fixed_overrides"] = [
                *matrix_cfg.get("fixed_overrides", []),
                f"source.checkpoint={checkpoint}",
            ]
    else:
        matrix_cfg["fixed_overrides"] = [
            *matrix_cfg.get("fixed_overrides", []),
            f"source.checkpoint={checkpoint}",
        ]

    matrix_cfg["fixed_overrides"] = [
        *matrix_cfg.get("fixed_overrides", []),
        f"run.path={output / 'compression_runs'}",
        f"compression.device={cfg['device']}",
    ]

    matrix_res = run_matrix(matrix_cfg, context=repository, resume_dir=output / "matrix")

    models: list[dict[str, Any]] = []
    for record in matrix_res["records"]:
        params = record["params"]
        retention = params.get("compression.retention_percentage")
        resolution = params.get("compression.resolution")
        bitwidth = params.get("compression.quantization_bit")
        tag, comp_type = format_compression_tag(retention, resolution, bitwidth)
        models.append({
            "tag": tag,
            "compression_type": comp_type,
            "retention": retention,
            "resolution": resolution,
            "bitwidth": bitwidth,
            "run_dir": record["run_dir"],
            "asset": record["artifact"],
        })

    payload: dict[str, Any] = {
        "dataset": dataset,
        "source_checkpoint": str(checkpoint),
        "models": models,
    }
    if finetuned_assets:
        payload["finetuned_compact_assets"] = {f"M{k:g}": v for k, v in finetuned_assets.items()}
    write_yaml(index_path, payload)
    return models, checkpoint


def _evaluate_solution_with_dynamics(
    solution_u: torch.nn.Module,
    arrays: Mapping[str, np.ndarray],
    *,
    device: str,
    batch_size: int,
    oracle_samples: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    x1 = torch.from_numpy(arrays["x1"])
    y1 = torch.from_numpy(arrays["y1"])
    x2 = arrays["x2"]
    predicted, diagnostics = evaluate_solution(
        solution_u, x1, y1, batch_size=batch_size, oracle_samples=oracle_samples,
    )
    next_preds = []
    with torch.no_grad():
        for start in range(0, len(x2), batch_size):
            batch_x2 = torch.from_numpy(x2[start : start + batch_size]).to(device)
            next_preds.append(solution_u(batch_x2).cpu())

    count = len(predicted)
    trajectories = merge_trajectory_parts([{
        "battery_index": np.tile(arrays["battery_index"], 2),
        "cycle_index": np.concatenate((arrays["cycle_index1"], arrays["cycle_index2"])),
        "y_true": np.concatenate((arrays["y1"], arrays["y2"])).reshape(-1),
        "y_pred": np.concatenate((predicted.numpy(), torch.cat(next_preds).numpy())).reshape(-1),
        "in_regression": np.concatenate((np.ones(count, dtype=bool), np.zeros(count, dtype=bool))),
    }])
    per_battery = summarize_trajectories_by_battery(trajectories)
    dynamics = summarize_trajectory_dynamics(per_battery)
    return {**diagnostics["metrics"], **dynamics}, per_battery, diagnostics


def _solution_cost_summary(solution_u: torch.nn.Module) -> dict[str, Any]:
    if isinstance(solution_u, (CompactKAN, LUTKAN)):
        cost = representation_cost(solution_u)
        return {
            "representation": cost.get("representation"),
            "active_edge_count": cost.get("active_edge_count"),
            "table_entries": cost.get("table_entries"),
            "parameter_count": cost.get("parameter_count"),
            "deployment_tensor_bytes": cost.get("deployment_tensor_bytes"),
            "runtime_state_bytes": cost.get("runtime_state_bytes"),
        }
    total_edges = sum(layer.in_features * layer.out_features for layer in solution_u.layers)
    state_bytes = int(tensor_bytes(solution_u))
    return {
        "representation": "dense",
        "active_edge_count": int(total_edges),
        "table_entries": None,
        "parameter_count": int(sum(p.numel() for p in solution_u.parameters())),
        "deployment_tensor_bytes": state_bytes,
        "runtime_state_bytes": state_bytes,
    }


def run_evaluation_stage(
    eval_cfg: dict[str, Any],
    source_checkpoint: str | Path,
    models: list[dict[str, Any]],
    repository: RepositoryContext,
    output: Path,
    *,
    dataset: str | None = None,
) -> dict[str, Any]:
    """阶段二：在指定 splits 上统一评测稠密基线与全部压缩资产（性能 + 体积 + 退化表）。"""
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = resolve_path(repository.root, source_checkpoint)
    source_cfg = read_yaml(checkpoint.parent.parent / "config.yaml")
    dataset_root = resolve_path(repository.root, source_cfg["data"]["dataset_root"])
    device = str(eval_cfg["device"])
    batch_size = int(eval_cfg["batch_size"])
    oracle_samples = int(eval_cfg["oracle_samples"])
    max_pairs = eval_cfg.get("max_pairs")
    splits = list(eval_cfg.get("splits") or [eval_cfg["split"]])

    dense_model = build_model(source_cfg["model"])
    initialize_model(dense_model, checkpoint, checkpoint_prefix="model.")
    dense_model.to(device).eval()

    by_split: dict[str, Any] = {}
    for split in splits:
        raw = read_soh_split(dataset_root, split)
        arrays = {key: value[:max_pairs] for key, value in raw.items()}

        dense_metrics, dense_batteries, _ = _evaluate_solution_with_dynamics(
            dense_model.solution_u,
            arrays,
            device=device,
            batch_size=batch_size,
            oracle_samples=oracle_samples,
        )
        dense_cost = _solution_cost_summary(dense_model.solution_u)
        dense_row = {
            "dataset": dataset,
            "tag": "dense_pikan",
            "compression_type": "dense",
            "split": split,
            "retention": 100.0,
            "resolution": None,
            "bitwidth": None,
            **dense_metrics,
            **dense_cost,
            "asset": str(checkpoint),
        }

        rows: list[dict[str, Any]] = [dense_row]
        per_battery_rows = [
            {"dataset": dataset, "tag": "dense_pikan", "split": split, **b}
            for b in dense_batteries
        ]
        degradation_rows: list[dict[str, Any]] = []

        for item in models:
            model = load_model_asset(item["asset"], device=device)
            model.eval()
            metrics, batteries, _ = _evaluate_solution_with_dynamics(
                model.solution_u,
                arrays,
                device=device,
                batch_size=batch_size,
                oracle_samples=oracle_samples,
            )
            cost = _solution_cost_summary(model.solution_u)
            comp_type = item.get("compression_type") or format_compression_tag(
                item.get("retention"), item.get("resolution"), item.get("bitwidth"),
            )[1]
            row = {
                "dataset": dataset,
                "tag": item["tag"],
                "compression_type": comp_type,
                "split": split,
                "retention": item["retention"],
                "resolution": item["resolution"],
                "bitwidth": item["bitwidth"],
                **metrics,
                **cost,
                "asset": item["asset"],
            }
            rows.append(row)
            per_battery_rows.extend(
                {"dataset": dataset, "tag": item["tag"], "split": split, **b}
                for b in batteries
            )
            degradation_rows.append({
                "dataset": dataset,
                "tag": item["tag"],
                "compression_type": comp_type,
                "split": split,
                "retention": item["retention"],
                "resolution": item["resolution"],
                "bitwidth": item["bitwidth"],
                **{
                    f"{metric}_delta_vs_dense": (
                        row[metric] - dense_row[metric]
                        if row[metric] is not None and dense_row[metric] is not None
                        else None
                    )
                    for metric in METRICS
                },
            })

        split_dir = output / split
        split_dir.mkdir(parents=True, exist_ok=True)
        write_csv(split_dir / "summary.csv", rows)
        write_yaml(split_dir / "summary.yaml", rows)
        write_csv(split_dir / "per_battery_metrics.csv", per_battery_rows)
        write_csv(split_dir / "compression_degradation.csv", degradation_rows)
        by_split[split] = {
            "model_count": len(rows),
            "compressed_count": len(models),
            "summary_csv": str(split_dir / "summary.csv"),
            "summary_yaml": str(split_dir / "summary.yaml"),
            "per_battery_csv": str(split_dir / "per_battery_metrics.csv"),
            "degradation_csv": str(split_dir / "compression_degradation.csv"),
            "_rows": rows,
        }

    primary = "test" if "test" in by_split else splits[-1]
    primary_rows = by_split[primary]["_rows"]
    write_csv(output / "summary.csv", primary_rows)
    write_yaml(output / "summary.yaml", primary_rows)
    for info in by_split.values():
        info.pop("_rows", None)

    return {
        "primary_split": primary,
        "splits": by_split,
        "summary_csv": str(output / "summary.csv"),
        "summary_yaml": str(output / "summary.yaml"),
        "model_count": len(primary_rows),
    }
