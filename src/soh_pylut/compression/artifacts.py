"""自包含压缩模型资产的单文件持久化与重建，不依赖历史运行加载。"""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from hydra.utils import instantiate
import torch
from torch import nn

from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.utils.io import ensure_dir


def _solution_meta(solution: nn.Module, model_cfg: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(solution, CompactKAN):
        return {
            "kind": "compact",
            "widths": list(solution.widths),
            "active_edges": [list(edge) for edge in solution.active_edges],
            "grid_size": solution.grid_size,
            "spline_order": solution.spline_order,
            "grid_range": list(solution.grid_range),
            "bitwidth": solution.bitwidth,
        }
    if isinstance(solution, LUTKAN):
        return {
            "kind": "lut",
            "widths": list(solution.widths),
            "active_edges": [list(edge) for edge in solution.active_edges],
            "resolution": solution.resolution,
            "bitwidth": solution.bitwidth,
            "lower": [layer.lower.detach().cpu().tolist() for layer in solution.layers],
            "upper": [layer.upper.detach().cpu().tolist() for layer in solution.layers],
        }
    return {"kind": "config", "cfg": deepcopy(dict(model_cfg["solution_u"]))}


def _build_solution(meta: Mapping[str, Any]) -> nn.Module:
    kind = meta["kind"]
    if kind == "compact":
        return CompactKAN(
            widths=meta["widths"],
            active_edges=meta["active_edges"],
            grid_size=meta["grid_size"],
            spline_order=meta["spline_order"],
            grid_range=meta["grid_range"],
            bitwidth=meta.get("bitwidth"),
        )
    if kind == "lut":
        return LUTKAN(
            widths=meta["widths"],
            active_edges=meta["active_edges"],
            resolution=meta["resolution"],
            bitwidth=meta["bitwidth"],
            lower=meta["lower"],
            upper=meta["upper"],
        )
    if kind == "config":
        return instantiate(dict(meta["cfg"]), _convert_="all")
    raise ValueError(f"unsupported solution_meta kind: {kind}")


def save_model_asset(
    path: str | Path,
    model: nn.Module,
    model_cfg: Mapping[str, Any],
) -> Path:
    """将压缩模型结构元信息与权重保存为单个自包含 .pt 文件，拒绝覆盖已有资产。"""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"model asset already exists: {target}")
    ensure_dir(target.parent)

    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    solution = model.solution_u
    if isinstance(solution, (LUTKAN, CompactKAN)) and solution.bitwidth is not None:
        for index, layer in enumerate(solution.layers):
            state[f"solution_u.layers.{index}.q_latent"] = layer.hard_codes().detach().cpu()

    container_cfg = getattr(model, "_container_cfg", None)
    if container_cfg is None:
        container_cfg = {
            key: deepcopy(value) for key, value in model_cfg.items() if key != "solution_u"
        }
    else:
        container_cfg = deepcopy(container_cfg)

    payload = {
        "container_cfg": container_cfg,
        "solution_meta": _solution_meta(solution, model_cfg),
        "state_dict": state,
    }
    torch.save(payload, target)
    return target


def load_model_asset(
    asset_path: str | Path | None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """从单个 .pt 压缩资产重建模型并严格加载权重，可直接作为 Hydra _target_。"""
    if asset_path is None:
        raise ValueError("model.asset_path must point to a model asset .pt file")
    payload = torch.load(Path(asset_path), map_location="cpu", weights_only=False)
    solution = _build_solution(payload["solution_meta"])
    container_cfg = dict(payload["container_cfg"])
    model = instantiate(
        deepcopy(container_cfg),
        solution_u=solution,
        freeze_dynamics=True,
        _convert_="all",
    )
    model._container_cfg = container_cfg
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device)


def export_calibrated_asset(
    source_asset: str | Path,
    checkpoint_path: str | Path,
    target_path: str | Path,
) -> Path:
    """从源压缩资产重建结构、加载校准 checkpoint 并导出单文件量化/紧凑资产。"""
    model = load_model_asset(source_asset, device="cpu")
    initialize_model(model, checkpoint_path, checkpoint_prefix="model.")
    return save_model_asset(target_path, model, {})
