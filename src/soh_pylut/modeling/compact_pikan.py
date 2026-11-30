"""仅为活动边分配参数的紧凑 B-spline KAN；物理容器复用 PhysicsSOHModel。"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers.active_edges import ActiveEdgeGraph, validate_active_edges
from .layers.bspline_kan import BSplineKAN, BSplineKANLayer, bspline_basis
from .layers.quantization import (
    hard_codes,
    quantized_bounds,
    round_half_away_from_zero,
    ste_replace,
)


class CompactKANLayer(nn.Module):
    """完整 base+spline 边函数；浮点模式存 [A]/[A,C]/[A]，量化模式存 q_latent[A,1+C] 与 scale[O]。"""

    def __init__(
        self, in_features: int, out_features: int, edges: Sequence[Sequence[int]],
        grid_size: int = 5, spline_order: int = 3,
        grid_range: Sequence[float] = (-1.0, 1.0),
        bitwidth: int | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.bitwidth = bitwidth
        self.graph = ActiveEdgeGraph(in_features, out_features, edges)
        count = len(edges)
        # 该表示由稠密权重转换或资产加载初始化，不另设一套随机初始化配方。
        if bitwidth is None:
            self.base_weight = nn.Parameter(torch.zeros(count))
            self.spline_weight = nn.Parameter(torch.zeros(count, grid_size + spline_order))
            self.spline_scaler = nn.Parameter(torch.ones(count))
        else:
            quantized_bounds(bitwidth)
            self.q_latent = nn.Parameter(torch.zeros(count, 1 + grid_size + spline_order))
            self.register_buffer("scale", torch.ones(out_features))
        lower, upper = grid_range
        knots = (
            torch.arange(-spline_order, grid_size + spline_order + 1)
            * ((upper - lower) / grid_size) + lower
        )
        self.register_buffer("grid", knots.expand(in_features, -1).contiguous())

    def hard_codes(self) -> Tensor:
        """物化真实整数编码；不会返回训练用 float32 latent。"""
        return hard_codes(self.q_latent, self.bitwidth)

    def edge_values(self, value: Tensor) -> Tensor:
        """由 [N,I] 输入计算 [N,A] 活动边值，不生成稠密边张量。"""
        src = self.graph.active_src.long()
        basis = bspline_basis(value, self.grid, self.spline_order)[:, src, :]
        if self.bitwidth is None:
            base_weight = self.base_weight.to(value)
            spline_weights = (self.spline_weight * self.spline_scaler[:, None]).to(value)
        else:
            q_min, q_max = quantized_bounds(self.bitwidth)
            codes = ste_replace(
                self.q_latent,
                round_half_away_from_zero(self.q_latent).clamp(q_min, q_max),
            )
            dst = self.graph.active_dst.long()
            weights = (codes * self.scale[dst, None]).to(value)
            base_weight = weights[:, 0]
            spline_weights = weights[:, 1:]
        base = F.silu(value[:, src]) * base_weight
        return base + (basis * spline_weights).sum(dim=-1)

    def forward(self, value: Tensor) -> Tensor:
        """将 [...,I] 转为 [...,O]，按规范目标片段归约。"""
        shape = value.shape
        flat = value.reshape(-1, self.in_features)
        return self.graph.reduce(self.edge_values(flat)).reshape(*shape[:-1], self.out_features)

    def copy_from_dense(self, source: BSplineKANLayer) -> None:
        """复制选定边和原始 knots；不修改源模型。"""
        src, dst = self.graph.active_src.long(), self.graph.active_dst.long()
        with torch.no_grad():
            self.base_weight.copy_(source.base_weight[dst, src])
            self.spline_weight.copy_(source.spline_weight[dst, src])
            self.spline_scaler.copy_(source.spline_scaler[dst, src])
            self.grid.copy_(source.grid)


class CompactKAN(nn.Module):
    """从规范 (layer,destination,source) 图构造可微的紧凑 KAN。"""

    def __init__(
        self, widths: Sequence[int], active_edges: Sequence[Sequence[int]],
        grid_size: int = 5, spline_order: int = 3,
        grid_range: Sequence[float] = (-1.0, 1.0),
        bitwidth: int | None = None,
    ) -> None:
        super().__init__()
        self.widths = tuple(widths)
        self.active_edges = validate_active_edges(widths, active_edges)
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = tuple(grid_range)
        self.bitwidth = bitwidth
        self.layers = nn.ModuleList(
            CompactKANLayer(
                source, target,
                [(dst, src) for layer, dst, src in self.active_edges if layer == index],
                grid_size, spline_order, grid_range, bitwidth=bitwidth,
            )
            for index, (source, target) in enumerate(zip(widths, widths[1:]))
        )

    @classmethod
    def from_dense(
        cls, source: BSplineKAN, active_edges: Sequence[Sequence[int]],
    ) -> "CompactKAN":
        """保留源网络的实际 grid 和选定参数，不运行训练。"""
        first = source.layers[0]
        result = cls(
            [first.in_features, *[layer.out_features for layer in source.layers]],
            active_edges, first.grid_size, first.spline_order,
            (float(first.grid[0, first.spline_order]),
             float(first.grid[0, -first.spline_order - 1])),
        ).to(first.base_weight)
        for target, layer in zip(result.layers, source.layers):
            target.copy_from_dense(layer)
        return result

    def forward(self, value: Tensor) -> Tensor:
        """按层计算 [...,widths[0]] → [...,widths[-1]]。"""
        for layer in self.layers:
            value = layer(value)
        return value
