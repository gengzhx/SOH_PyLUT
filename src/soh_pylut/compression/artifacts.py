"""完整压缩模型资产：显式配置、真实编码和完整性摘要，不依赖历史运行加载。"""

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.layers.quantization import quantized_bounds
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.components import build_model
from soh_pylut.utils.io import file_hashe, read_yaml, write_yaml

from .cost import representation_cost, tensor_bytes


def state_hash(module: nn.Module) -> str:
    """对排序后的名称、dtype、shape、原始张量字节计算稳定内容摘要。"""
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(str(value.dtype).encode())
        digest.update(b"\0")
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(b"\0")
        digest.update(value.view(torch.uint8).numpy().tobytes())
        digest.update(b"\n")
    return digest.hexdigest()




def solution_config(solution: CompactKAN | LUTKAN) -> dict[str, Any]:
    """由实际图与域生成可被 Hydra 重建的配置，不保存表值副本。"""
    cfg = {
        "widths": list(solution.widths),
        "active_edges": [list(edge) for edge in solution.active_edges],
    }
    if isinstance(solution, CompactKAN):
        cfg.update({
            "_target_": "soh_pylut.modeling.compact_pikan.CompactKAN",
            "grid_size": solution.grid_size, "spline_order": solution.spline_order,
            "grid_range": list(solution.grid_range),
        })
    else:
        cfg.update({
            "_target_": "soh_pylut.modeling.lut_pikan.LUTKAN",
            "resolution": solution.resolution, "bitwidth": solution.bitwidth,
            "lower": [layer.lower.detach().cpu().tolist() for layer in solution.layers],
            "upper": [layer.upper.detach().cpu().tolist() for layer in solution.layers],
        })
    return cfg


def replace_solution_config(
    model_cfg: Mapping[str, Any], solution: CompactKAN | LUTKAN,
) -> dict[str, Any]:
    """只替换现有物理容器的解网络声明，不复制 DDMM 的实现。"""
    cfg = deepcopy(dict(model_cfg))
    cfg["solution_u"] = solution_config(solution)
    cfg["freeze_dynamics"] = True
    return cfg


def _numeric_contract(solution: nn.Module) -> dict[str, Any]:
    """将固定计算语义写入资产；这些字段是格式声明，不是第二份可调配置。"""
    numeric = {
        "edge_function": "full_base_plus_spline_phi",
        "edge_order": "layer_destination_source",
    }
    if isinstance(solution, LUTKAN):
        numeric.update({
            "table_layout": "active_edge_resolution",
            "sampling_dtype": "float32", "sampling_grid": "uniform_closed_inclusive",
            "input_oob": "clamp_with_input_ste",
            "interpolation": "linear",
        })
        if solution.bitwidth is not None:
            lower, upper = quantized_bounds(solution.bitwidth)
            numeric.update({
                "q_min": lower, "q_max": upper,
                "rounding": "half_away_from_zero", "fraction_bits": 15,
                "scale_granularity": "destination",
                "hard_forward": "reference_float32_integer_simulation",
                "accumulator_contract": "checked_int32_range",
                "storage_dtype": "int16" if solution.bitwidth == 16 else "int8",
            })
    return numeric


def save_model_asset(
    directory: str | Path, model: nn.Module, model_cfg: Mapping[str, Any],
    *, kind: str, provenance: Mapping[str, Any] | None = None,
) -> Path:
    """新建自包含研究 bundle，含完整 DDMM；量化表以真实整数 dtype 落盘。

    q_latent 的小数部分不会作为推理资产保存；该资产不是 optimizer/latent 续训快照。
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    solution = model.solution_u
    if isinstance(solution, LUTKAN) and solution.bitwidth is not None:
        for index, layer in enumerate(solution.layers):
            state[f"solution_u.layers.{index}.q_latent"] = layer.hard_codes().detach().cpu()
    weights = root / "weights.pt"
    torch.save(state, weights)
    cost = (
        representation_cost(solution)
        if isinstance(solution, (CompactKAN, LUTKAN))
        else {"representation": "dense", "runtime_state_bytes": tensor_bytes(solution)}
    )
    manifest = {
        "schema_version": "soh-compression-asset-v1", "kind": kind,
        "model": deepcopy(dict(model_cfg)),
        "weights": {"path": weights.name, "sha256": file_hashe(weights)},
        "provenance": dict(provenance or {}), "cost": cost,
        "numeric": _numeric_contract(solution),
        "bundle": {
            "contains_ddmm": True,
            "ddmm_bytes": tensor_bytes(model.dynamical_F),
            "ddmm_sha256": state_hash(model.dynamical_F),
            "weights_file_bytes": weights.stat().st_size,
            "optimizer_resume_supported": False,
            "quantized_latent_fraction_preserved": False,
        },
    }
    return write_yaml(root / "manifest.yaml", manifest)


def load_model_asset(
    manifest_path: str | Path, *, device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """核对文件摘要后严格重建；只依赖该目录的配置与权重，不读取上游 checkpoint。"""
    path = Path(manifest_path)
    manifest = read_yaml(path)
    if manifest["schema_version"] != "soh-compression-asset-v1":
        raise ValueError("unsupported compression asset schema")
    weights = path.parent / manifest["weights"]["path"]
    if file_hashe(weights) != manifest["weights"]["sha256"]:
        raise ValueError("compression asset weights hash mismatch")
    model = initialize_model(build_model(manifest["model"]), weights).to(device)
    if manifest["numeric"] != _numeric_contract(model.solution_u):
        raise ValueError("unsupported compression asset numeric contract")
    return model, manifest
