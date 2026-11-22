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



def save_model_asset(
    directory: str | Path,
    model: nn.Module,
    model_cfg: Mapping[str, Any],
) -> Path:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    solution = model.solution_u
    if isinstance(solution, LUTKAN) and solution.bitwidth is not None:
        for index, layer in enumerate(solution.layers):
            state[f"solution_u.layers.{index}.q_latent"] = layer.hard_codes().detach().cpu()
    weights = root / "weights.pt"
    torch.save(state, weights)
    manifest = {
        "model": deepcopy(dict(model_cfg)),
        "weights": weights.name,
    }
    return write_yaml(root / "manifest.yaml", manifest)


def load_model_asset(
    manifest_path: str | Path, *, device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    path = Path(manifest_path)
    manifest = read_yaml(path)
    weights = path.parent / manifest["weights"]
    model = initialize_model(build_model(manifest["model"]), weights).to(device)
    return model, manifest