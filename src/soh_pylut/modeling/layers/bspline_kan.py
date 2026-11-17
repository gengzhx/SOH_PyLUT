"""独立组织的稠密 B-spline KAN：完整 base+spline 标量边函数。"""

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def bspline_basis(value: Tensor, grid: Tensor, spline_order: int) -> Tensor:
    """对 [N,I] 坐标和 [I,K] knots 计算 [N,I,K-order-1] 基函数。

    稠密前向、紧凑边和离线采样共用同一递推，避免转换时改变边函数。
    """
    x = value.unsqueeze(-1)
    grid = grid.to(value)
    basis = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(value.dtype)
    for degree in range(1, spline_order + 1):
        left = (
            (x - grid[:, : -(degree + 1)])
            / (grid[:, degree:-1] - grid[:, : -(degree + 1)])
            * basis[:, :, :-1]
        )
        right = (
            (grid[:, degree + 1 :] - x)
            / (grid[:, degree + 1 :] - grid[:, 1:-degree])
            * basis[:, :, 1:]
        )
        basis = torch.nan_to_num(left + right)
    return basis.contiguous()


class BSplineKANLayer(nn.Module):
    """按 source 求和的 KAN 层，不含 bias、网格更新或额外正则。

    输入 [...,in_features]，输出 [...,out_features]。
    edge_values 输入 [N,I]，返回 [N,I,O]，暴露完整边函数而非仅 spline。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        enable_standalone_scale_spline: bool = True,
        base_activation: nn.Module | None = None,
        grid_range: Sequence[float] = (-1.0, 1.0),
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = nn.SiLU() if base_activation is None else base_activation
        spacing = (grid_range[1] - grid_range[0]) / grid_size
        knots = (
            torch.arange(-spline_order, grid_size + spline_order + 1)
            * spacing + grid_range[0]
        )
        self.register_buffer("grid", knots.expand(in_features, -1).contiguous())
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """对齐参考 base/scaler 初始化及随机曲线的伪逆拟合。"""
        nn.init.kaiming_uniform_(
            self.base_weight, a=math.sqrt(5) * max(self.scale_base, 1e-12)
        )
        with torch.no_grad():
            curve = (
                torch.rand(
                    self.grid_size + 1, self.in_features, self.out_features,
                    device=self.grid.device, dtype=self.grid.dtype,
                ) - 0.5
            ) * self.scale_noise / self.grid_size
            points = self.grid[:, self.spline_order : -self.spline_order].T
            design = self.b_splines(points).transpose(0, 1)
            fitted = torch.linalg.pinv(design) @ curve.transpose(0, 1)
            self.spline_weight.copy_(fitted.permute(2, 0, 1))
            if self.enable_standalone_scale_spline:
                nn.init.kaiming_uniform_(
                    self.spline_scaler,
                    a=math.sqrt(5) * max(self.scale_spline, 1e-12),
                )

    def b_splines(self, value: Tensor) -> Tensor:
        """使用 Cox–de Boor 递推，返回 [N,I,grid_size+spline_order]。"""
        return bspline_basis(value, self.grid, self.spline_order)

    @property
    def scaled_spline_weight(self) -> Tensor:
        """返回已应用逐边 scaler 的系数。"""
        if self.enable_standalone_scale_spline:
            return self.spline_weight * self.spline_scaler.unsqueeze(-1)
        return self.spline_weight * self.scale_spline

    def edge_values(self, value: Tensor) -> Tensor:
        """返回 [N,I,O] 完整边值；沿 I 求和即为层输出。"""
        base = self.base_activation(value).unsqueeze(-1) * self.base_weight.T
        spline = torch.einsum(
            "nic,oic->nio", self.b_splines(value), self.scaled_spline_weight
        )
        return base + spline

    def forward(self, value: Tensor) -> Tensor:
        """向量化求和，避免在常规预测时物化全部边值。"""
        shape = value.shape
        flat = value.reshape(-1, self.in_features)
        base = F.linear(self.base_activation(flat), self.base_weight)
        spline = F.linear(
            self.b_splines(flat).flatten(1),
            self.scaled_spline_weight.flatten(1),
        )
        return (base + spline).reshape(*shape[:-1], self.out_features)


class BSplineKAN(nn.Module):
    """由 widths 和共享层参数构造 KAN；输入输出均为 Tensor。"""

    def __init__(self, widths: Sequence[int], **layer_kwargs: Any) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            BSplineKANLayer(source, target, **layer_kwargs)
            for source, target in zip(widths, widths[1:])
        )

    def forward(self, value: Tensor) -> Tensor:
        """按层计算 [...,widths[0]] → [...,widths[-1]]。"""
        for layer in self.layers:
            value = layer(value)
        return value
