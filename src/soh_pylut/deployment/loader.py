"""统一加载待部署 SOH 解网络（剥离 DDMM 与训练状态）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hydra.utils import instantiate
import torch
from torch import nn

from soh_pylut.compression.artifacts import load_model_asset
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.layers.bspline_kan import BSplineKAN
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.utils.io import read_yaml


@dataclass(frozen=True)
class LoadedSolution:
    """剥离 DDMM 后的纯净解网络及元数据。"""

    tag: str
    representation: str
    solution: BSplineKAN | CompactKAN | LUTKAN
    widths: tuple[int, ...]
    active_edge_count: int
    bitwidth: int | None
    resolution: int | None
    source_path: str
    source_kind: str


def _infer_representation(solution: nn.Module) -> str:
    if isinstance(solution, BSplineKAN):
        return "dense"
    if isinstance(solution, CompactKAN):
        return "compact" if solution.bitwidth is None else "quantized_compact"
    if isinstance(solution, LUTKAN):
        return "float_lut" if solution.bitwidth is None else "quantized_lut"
    raise TypeError(f"unsupported solution_u type for MCU deployment: {type(solution).__name__}")


def _infer_widths(solution: BSplineKAN | CompactKAN | LUTKAN) -> tuple[int, ...]:
    if isinstance(solution, (CompactKAN, LUTKAN)):
        return tuple(int(w) for w in solution.widths)
    layers = solution.layers
    return (int(layers[0].in_features), *(int(layer.out_features) for layer in layers))


def _infer_active_edges(solution: BSplineKAN | CompactKAN | LUTKAN) -> int:
    if isinstance(solution, (CompactKAN, LUTKAN)):
        return len(solution.active_edges)
    return sum(int(layer.in_features) * int(layer.out_features) for layer in solution.layers)


def _infer_tag(solution: BSplineKAN | CompactKAN | LUTKAN, explicit_tag: str | None) -> str:
    if explicit_tag:
        return explicit_tag
    if isinstance(solution, BSplineKAN):
        return "dense_pikan"
    if isinstance(solution, CompactKAN):
        if solution.bitwidth is None:
            return f"compact_e{len(solution.active_edges)}"
        return f"qcompact_e{len(solution.active_edges)}_B{solution.bitwidth}"
    bit_label = "float" if solution.bitwidth is None else f"B{solution.bitwidth}"
    return f"lut_e{len(solution.active_edges)}_R{solution.resolution}_{bit_label}"


def load_solution_for_deployment(
    *,
    asset_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    tag: str | None = None,
) -> LoadedSolution:
    """从压缩/后校准 .pt 资产或训练 best.ckpt 加载解网络，剥离 DDMM。"""
    if (asset_path is None) == (checkpoint_path is None):
        raise ValueError("specify exactly one of asset_path or checkpoint_path")

    if asset_path is not None:
        resolved = Path(asset_path).resolve()
        model = load_model_asset(resolved, device="cpu")
        source_kind = "asset"
    else:
        resolved = Path(checkpoint_path).resolve()
        train_cfg_path = resolved.parent.parent / "config.yaml"
        if not train_cfg_path.is_file():
            raise FileNotFoundError(f"training config snapshot not found next to checkpoint: {train_cfg_path}")
        train_cfg = read_yaml(train_cfg_path)
        model = instantiate(train_cfg["model"], _convert_="all")
        initialize_model(model, resolved, checkpoint_prefix="model.")
        source_kind = "checkpoint"

    model.eval()
    solution = model.solution_u
    if not isinstance(solution, (BSplineKAN, CompactKAN, LUTKAN)):
        raise TypeError(f"expected BSplineKAN/CompactKAN/LUTKAN, got {type(solution).__name__}")
    solution = solution.cpu().eval()

    return LoadedSolution(
        tag=_infer_tag(solution, tag),
        representation=_infer_representation(solution),
        solution=solution,
        widths=_infer_widths(solution),
        active_edge_count=_infer_active_edges(solution),
        bitwidth=solution.bitwidth if isinstance(solution, (LUTKAN, CompactKAN)) else None,
        resolution=solution.resolution if isinstance(solution, LUTKAN) else None,
        source_path=str(resolved),
        source_kind=source_kind,
    )
