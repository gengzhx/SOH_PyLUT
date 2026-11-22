"""不含训练的剪枝、LUT 采样与量化；精度恢复由 Postcalibration 负责。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import torch

from soh_pylut.compression.artifacts import (
    replace_solution_config,
    save_model_asset,
)
from soh_pylut.compression.domains import trace_domains
from soh_pylut.compression.lut_builder import build_float_lut
from soh_pylut.compression.pruning import build_pruned_mask, edge_importance, rank_edges
from soh_pylut.compression.quantization import quantize_lut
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
) -> tuple[dict[str, Any], Path]:
    raw_checkpoint = cfg["source"].get("checkpoint")
    if not raw_checkpoint:
        raise ValueError("source.checkpoint must explicitly name a model checkpoint")
    checkpoint = resolve_path(repository.root, raw_checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return read_yaml(checkpoint.parent.parent / "config.yaml"), checkpoint




def run_compress(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
) -> dict[str, Any]:
    """显式 checkpoint/紧凑资产 → 纯压缩转换 → 冻结后可选评价。

    不训练，不自动搜索历史模型，不使用 Test 选择 M/R/B。
    零训练转换只读取 train 的必要输入；评价 split 在全部成员冻结后才打开。
    """
    repository = context if context is not None else require_repository_root()
    if cfg["run"].get("ckpt_path") is not None:
        raise ValueError("compression creates a new run; use source.checkpoint, not run.ckpt_path")
    
    settings = cfg["compression"]
    retention = settings.get("retention_percentage")
    resolution = settings.get("resolution")
    bitwidth = settings.get("quantization_bit")
    if bitwidth is not None and resolution is None:
        raise ValueError("compression.resolution is required when compression.quantization_bit is set")
    
    source_cfg, checkpoint = _source_configuration(cfg, repository) #获得原始模型的cfg
    dataset = repository.root / source_cfg["data"]["dataset_root"]

    run = prepare_run(cfg, context=repository)
    write_yaml(run.path / "config.yaml", cfg)
    result: dict[str, Any] = {"status": "running", "run_dir": str(run.path)}

    try:
        settings = cfg["compression"]
        device = settings["device"]

        source = initialize_model(
            build_model(source_cfg["model"]), checkpoint, checkpoint_prefix="model.",
        ).to(device)
        source.eval()

        solution = source.solution_u
        train = None
        if retention is not None or resolution is not None:
            train = {
                key: torch.from_numpy(value[:cfg["limits"]["train_pairs"]])
                for key, value in read_soh_split(
                    dataset, "train", ("x1", "x2", "battery_index"),
                ).items()
            }
        # 1. 剪枝（retention_percentage 非空且 < 100 时执行）
        if retention is not None and float(retention) < 100.0:
            scores = edge_importance(solution, train, settings["chunk_size"])
            rankings = rank_edges(scores)
            widths = [solution.layers[0].in_features] + [
                layer.out_features for layer in solution.layers
            ]
            edges = build_pruned_mask(widths, rankings, float(retention))
            solution = CompactKAN.from_dense(solution, edges)

        # 2. LUT 化（resolution 非空时执行）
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
            
        # 3. 量化（quantization_bit 非空时执行）
        if bitwidth is not None:
            solution = quantize_lut(solution, int(bitwidth))

         # 4. 只保存最终模型资产（不再记录复杂 provenance）
                # 4. 只保存最终模型资产
        source.solution_u = solution
        source.dynamical_F.requires_grad_(False)
        final_cfg = (
            replace_solution_config(source_cfg["model"], solution)
            if isinstance(solution, (CompactKAN, LUTKAN))
            else source_cfg["model"]
        )
        manifest_path = save_model_asset(
            run.path / "asset",
            source,
            final_cfg,
        )

        result.update({
            "status": "success",
            "manifest": str(manifest_path),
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