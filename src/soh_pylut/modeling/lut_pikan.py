"""R32 活动边 Float/B4/B8/B16 LUT 网络，不依赖转换编排或参考包。"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .layers.active_edges import ActiveEdgeGraph, validate_active_edges
from .layers.lut import clamp_statistics, gather_endpoints, lookup_coordinates
from .layers.quantization import (
    INT32_MAX, INT32_MIN, Q15, hard_codes, integer_interpolation,
    quantized_bounds, quantized_interpolation, round_half_away_from_zero,
    ste_replace,
)


class LUTLayer(nn.Module):
    """一层 [A,R] 表和活动图；量化模式仅 q_latent 可训练，scale/域冻结。"""

    def __init__(
        self, in_features: int, out_features: int, edges: Sequence[Sequence[int]],
        lower: Sequence[float], upper: Sequence[float], resolution: int,
        bitwidth: int | None = None,
    ) -> None:
        super().__init__()
        if resolution < 2:
            raise ValueError("LUT resolution must be at least two")
        self.graph = ActiveEdgeGraph(in_features, out_features, edges)
        self.resolution = resolution
        self.bitwidth = bitwidth
        self.register_buffer("lower", torch.tensor(lower, dtype=torch.float32))
        self.register_buffer("upper", torch.tensor(upper, dtype=torch.float32))
        if not bool(torch.all(self.upper > self.lower)):
            raise ValueError("LUT domains must be strictly increasing")
        if bitwidth is None:
            self.register_buffer("table", torch.zeros(len(edges), resolution))
        else:
            quantized_bounds(bitwidth)
            self.q_latent = nn.Parameter(torch.zeros(len(edges), resolution))
            self.register_buffer("scale", torch.ones(out_features))

    def hard_codes(self) -> Tensor:
        """物化真实整数编码；不会返回训练用 float32 latent。"""
        return hard_codes(self.q_latent, self.bitwidth)

    def forward(
        self, value: Tensor, *, return_telemetry: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        """硬前向保留 R32 STE，量化后按目标节点累加再反量化。"""
        if not bool(torch.isfinite(value).all()):
            raise ValueError("LUT input contains a nonfinite value")
        left, fraction, distance = lookup_coordinates(
            value,
            self.graph,
            self.lower,
            self.upper,
            self.resolution,
            compute_distance=return_telemetry,
            edge_input=self.graph.gather_from_source(value),
        )
        overflow_count = saturation_count = 0
        if self.bitwidth is None:
            first, second = gather_endpoints(self.table, left)
            output = self.graph.reduce(first + fraction * (second - first))
        else:
            q_min, q_max = quantized_bounds(self.bitwidth)
            rounded = round_half_away_from_zero(self.q_latent)
            codes = ste_replace(self.q_latent, rounded.clamp(q_min, q_max))
            first, second = gather_endpoints(codes, left)
            edges = quantized_interpolation(first, second, fraction)
            accumulated = self.graph.reduce(edges)
            overflow_mask = (accumulated < INT32_MIN) | (accumulated > INT32_MAX)
            output = accumulated * self.scale[None, :]
            if return_telemetry:
                overflow_count = int(torch.count_nonzero(overflow_mask).item())
                saturation_count = int(torch.count_nonzero(
                    (rounded < q_min) | (rounded > q_max)
                ).item())
                has_error = bool(overflow_count or not bool(torch.isfinite(output).all()))
            else:
                has_error = bool(
                    (overflow_mask.any() | (~torch.isfinite(output)).any()).item()
                )
            if has_error:
                raise ArithmeticError("quantized hard forward overflowed or produced a nonfinite value")
        if not return_telemetry:
            return output
        return output, {
            **clamp_statistics(distance),
            "code_saturation_count": saturation_count,
            "accumulator_overflow_count": overflow_count,
            "nonfinite_count": int(torch.count_nonzero(~torch.isfinite(output)).item()),
        }

    def integer_oracle(self, value: np.ndarray) -> np.ndarray:
        """精确整数插值/累加 oracle；输入寻址与反量化仍使用浮点。"""
        src = self.graph.active_src.detach().cpu().numpy().astype(np.int64)
        lo = self.lower.detach().cpu().numpy()[src]
        hi = self.upper.detach().cpu().numpy()[src]
        clipped = np.clip(np.asarray(value, dtype=np.float32)[:, src], lo, hi)
        position = np.clip(
            (clipped - lo) / (hi - lo) * (self.resolution - 1),
            0, self.resolution - 1,
        )
        left = np.clip(np.floor(position).astype(np.int64), 0, self.resolution - 2)
        fraction = position - left
        alpha = np.clip(np.floor(fraction * Q15 + 0.5), 0, Q15).astype(np.int64)
        codes = self.hard_codes().detach().cpu().numpy().astype(np.int64)
        rows = np.arange(codes.shape[0])[None, :]
        edges = integer_interpolation(codes[rows, left], codes[rows, left + 1], alpha)
        offsets = self.graph.offsets.detach().cpu().numpy()
        output = np.zeros((value.shape[0], self.graph.out_features), dtype=np.int64)
        for dst in range(self.graph.out_features):
            output[:, dst] = edges[:, offsets[dst] : offsets[dst + 1]].sum(axis=1, dtype=np.int64)
        if np.any(output < INT32_MIN) or np.any(output > INT32_MAX):
            raise ArithmeticError("integer oracle accumulator overflow")
        return (
            output.astype(np.float32) * self.scale.detach().cpu().numpy()[None, :]
        ).astype(np.float32)


class LUTKAN(nn.Module):
    """五层解网络的查表表示；可嵌入现有 PhysicsSOHModel/BatchInputAdapter。"""

    def __init__(
        self, widths: Sequence[int], active_edges: Sequence[Sequence[int]],
        lower: Sequence[Sequence[float]], upper: Sequence[Sequence[float]],
        resolution: int, bitwidth: int | None = None,
    ) -> None:
        super().__init__()
        self.widths = tuple(widths)
        self.active_edges = validate_active_edges(widths, active_edges)
        self.resolution = resolution
        self.bitwidth = bitwidth
        self.layers = nn.ModuleList(
            LUTLayer(
                source, target,
                [(dst, src) for layer, dst, src in self.active_edges if layer == index],
                lower[index], upper[index], resolution, bitwidth,
            )
            for index, (source, target) in enumerate(zip(widths, widths[1:]))
        )

    def forward(
        self, value: Tensor, *, return_telemetry: bool = False,
    ) -> Tensor | tuple[Tensor, list[dict[str, Any]]]:
        """[B,I] → [B,O]；可选返回每层 clamp/数值统计，不改变预测。"""
        rows = []
        for index, layer in enumerate(self.layers):
            if return_telemetry:
                value, row = layer(value, return_telemetry=True)
                rows.append({"layer": index, **row})
            else:
                value = layer(value)
        return (value, rows) if return_telemetry else value

    def integer_oracle(self, value: np.ndarray) -> np.ndarray:
        """串联每层整数 oracle，不替换默认参考浮点硬前向。"""
        for layer in self.layers:
            value = layer.integer_oracle(value)
        return value
