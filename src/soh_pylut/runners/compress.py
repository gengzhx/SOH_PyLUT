"""不含训练的剪枝、LUT 采样与量化；精度恢复由 Postcalibration 负责。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import torch

from soh_pylut.compression.artifacts import load_model_asset, save_model_asset
from soh_pylut.compression.domains import trace_domains
from soh_pylut.compression.lut_builder import build_float_lut
from soh_pylut.compression.pruning import build_pruned_mask, edge_importance, rank_edges
from soh_pylut.compression.quantization import quantize_compact_kan, quantize_lut
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.runners.components import build_model
from soh_pylut.runtime.context import RepositoryContext, prepare_run, require_repository_root
from soh_pylut.runtime.paths import  resolve_path
from soh_pylut.utils.io import read_yaml, write_yaml
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.modeling.layers.active_edges import all_active_edges

def _source_configuration(
    cfg: dict[str, Any], repository: RepositoryContext,
) -> tuple[str, dict[str, Any] | None, Path, Path | None]:
    raw_checkpoint = cfg["source"].get("checkpoint")
    raw_asset = cfg["source"].get("asset")
    if bool(raw_checkpoint) == bool(raw_asset):
        raise ValueError("set exactly one of source.checkpoint or source.asset")
    if raw_checkpoint:
        checkpoint = resolve_path(repository.root, raw_checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        source_cfg = read_yaml(checkpoint.parent.parent / "config.yaml")
        return "checkpoint", source_cfg, checkpoint, repository.root / source_cfg["data"]["dataset_root"]

    asset_path = resolve_path(repository.root, raw_asset)
    if not asset_path.is_file():
        raise FileNotFoundError(asset_path)
    raw_root = cfg["source"].get("dataset_root")
    dataset_root = resolve_path(repository.root, raw_root) if raw_root else None
    return "asset", None, asset_path, dataset_root




def run_compress(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
) -> dict[str, Any]:
    """显式 checkpoint/微调紧凑资产 → 剪枝/采样/量化 → 冻结后保存单文件资产。

    不训练，不自动搜索历史模型，不使用 Test 选择 M/R/B。
    零训练转换只读取 train 的必要输入；评价 split 在全部成员冻结后才打开。
    """
    repository = context if context is not None else require_repository_root()
    if cfg["run"].get("ckpt_path") is not None:
        raise ValueError("compression creates a new run; use source.checkpoint/source.asset, not run.ckpt_path")
    
    settings = cfg["compression"]
    retention = settings.get("retention_percentage")
    resolution = settings.get("resolution")
    bitwidth = settings.get("quantization_bit")

    source_kind, source_cfg, source_path, dataset = _source_configuration(cfg, repository)

    run = prepare_run(cfg, context=repository)
    write_yaml(run.path / "config.yaml", cfg)
    result: dict[str, Any] = {"status": "running", "run_dir": str(run.path)}

    try:
        settings = cfg["compression"]
        device = settings["device"]

        if source_kind == "checkpoint":
            source_model_cfg = source_cfg["model"]
            source = initialize_model(
                build_model(source_model_cfg, run=run), source_path, checkpoint_prefix="model.",
            ).to(device)
        else:
            source = load_model_asset(source_path, device=device)
            source_model_cfg = getattr(source, "_container_cfg", None) or {}
        source.eval()

        solution = source.solution_u
        if isinstance(solution, LUTKAN):
            raise TypeError("source.asset must contain BSplineKAN or unquantized CompactKAN, got LUTKAN")
        if isinstance(solution, CompactKAN) and solution.bitwidth is not None:
            raise ValueError("source.asset must be a continuous (unquantized) CompactKAN before sampling/quantization")

        needs_train = (
            (retention is not None and float(retention) < 100.0 and not isinstance(solution, CompactKAN))
            or resolution is not None
        )
        train = None
        if needs_train:
            if dataset is None:
                raise ValueError("source.dataset_root must be set when pruning dense model or sampling LUT from source.asset")
            train = {
                key: torch.from_numpy(value[:cfg["limits"]["train_pairs"]])
                for key, value in read_soh_split(
                    dataset, "train", ("x1", "x2", "battery_index"),
                ).items()
            }
        # 1. 剪枝（retention_percentage 非空且 < 100 时执行；若输入已是微调后的 CompactKAN 则直接沿用其活动边）
        if retention is not None and float(retention) < 100.0 and not isinstance(solution, CompactKAN):
            scores = edge_importance(solution, train, settings["chunk_size"])
            rankings = rank_edges(scores)
            widths = [solution.layers[0].in_features] + [
                layer.out_features for layer in solution.layers
            ]
            edges = build_pruned_mask(widths, rankings, float(retention))
            solution = CompactKAN.from_dense(solution, edges)

        # 2. LUT 化（resolution 非空时执行）
        if resolution is not None:
            if not isinstance(solution, CompactKAN):
                widths = [solution.layers[0].in_features] + [
                    layer.out_features for layer in solution.layers
                ]
                solution = CompactKAN.from_dense(solution, all_active_edges(widths))
            domains = trace_domains(
                solution, train["x1"], settings["chunk_size"], **settings["domain"],
            )
            solution = build_float_lut(solution, domains, int(resolution))

        # 3. 量化（quantization_bit 非空时执行；支持 LUT 量化与仅/剪枝后 KAN 权重量化）
        if bitwidth is not None:
            if isinstance(solution, LUTKAN):
                solution = quantize_lut(solution, int(bitwidth))
            else:
                if not isinstance(solution, CompactKAN):
                    widths = [solution.layers[0].in_features] + [
                        layer.out_features for layer in solution.layers
                    ]
                    solution = CompactKAN.from_dense(solution, all_active_edges(widths))
                solution = quantize_compact_kan(solution, int(bitwidth))

        # 4. 只保存最终单文件模型资产
        source.solution_u = solution
        source.dynamical_F.requires_grad_(False)
        asset_path = save_model_asset(
            run.path / "asset.pt",
            source,
            source_model_cfg,
        )

        result.update({
            "status": "success",
            "asset": str(asset_path),
        })
        write_yaml(run.path / "compression_result.yaml", result)
        return result
    except BaseException as error:
        result.update({
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "error": {"type": type(error).__name__, "message": str(error)},
        })
        write_yaml(run.path / "compression_result.yaml", result)
        raise