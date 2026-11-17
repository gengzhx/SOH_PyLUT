"""将完整活动边函数采样为整域闭区间 Float LUT。"""

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from soh_pylut.modeling.compact_pikan import CompactKAN, CompactKANLayer
from soh_pylut.modeling.layers.bspline_kan import bspline_basis
from soh_pylut.modeling.lut_pikan import LUTKAN

from .domains import LayerDomain


def sample_active_edges(layer: CompactKANLayer, nodes: Tensor) -> Tensor:
    """直接计算 [A,R] 坐标对应的完整边值，返回 CPU float32 表。

    不重新拟合 spline，不把 full_phi 替换成仅 spline；使用与训练一致的基函数。
    """
    nodes = nodes.to(layer.base_weight)
    grid = layer.grid[layer.graph.active_src.long()]
    basis = bspline_basis(nodes.T, grid, layer.spline_order).permute(1, 0, 2)
    weights = layer.spline_weight * layer.spline_scaler[:, None]
    values = F.silu(nodes) * layer.base_weight[:, None] + (
        basis * weights[:, None, :]
    ).sum(-1)
    return values.detach().cpu().float().contiguous()


def build_float_lut(
    solution: CompactKAN, domains: Sequence[LayerDomain], resolution: int,
) -> LUTKAN:
    """每个源节点生成 R 个含左右端点的等距点，只保存活动边表项。"""
    result = LUTKAN(
        solution.widths, solution.active_edges,
        [domain.lower.tolist() for domain in domains],
        [domain.upper.tolist() for domain in domains], resolution,
    )
    fraction = torch.linspace(0, 1, resolution, dtype=torch.float32)
    with torch.no_grad():
        for source, domain, target in zip(solution.layers, domains, result.layers):
            nodes = (
                domain.lower[:, None]
                + (domain.upper - domain.lower)[:, None] * fraction
            )
            table = sample_active_edges(source, nodes[source.graph.active_src.cpu().long()])
            if not bool(torch.isfinite(table).all()):
                raise ValueError("LUT sampling produced a nonfinite table")
            target.table.copy_(table)
    return result
