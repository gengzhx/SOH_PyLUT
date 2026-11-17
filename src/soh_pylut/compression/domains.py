"""按 R32 实际入口追踪训练 x_current 的逐层输入域。"""

from dataclasses import dataclass

import torch
from torch import Tensor

from soh_pylut.modeling.compact_pikan import CompactKAN


@dataclass(frozen=True)
class LayerDomain:
    """[I] float32 观测极值和加留白后的边界；同层出边共享源节点域。"""

    lower: Tensor
    upper: Tensor
    observed_lower: Tensor
    observed_upper: Tensor


def trace_domains(
    solution: CompactKAN, x_current: Tensor, batch_size: int = 2048,
    margin_fraction: float = 0.02, margin_floor: float = 0.0001,
) -> tuple[LayerDomain, ...]:
    """只追踪传入训练当前端点，不隐式补 x_next，不使用验证/测试数据。"""
    minima = [torch.full((width,), torch.inf) for width in solution.widths[:-1]]
    maxima = [torch.full((width,), -torch.inf) for width in solution.widths[:-1]]
    training = solution.training
    device = next(solution.parameters()).device
    solution.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(x_current), batch_size):
                chunk = x_current[start : start + batch_size]
                current = chunk.to(device=device, dtype=torch.float32)
                for index, layer in enumerate(solution.layers):
                    minima[index] = torch.minimum(minima[index], current.amin(0).cpu())
                    maxima[index] = torch.maximum(maxima[index], current.amax(0).cpu())
                    current = layer(current)
    finally:
        solution.train(training)
    domains = []
    for lower, upper in zip(minima, maxima):
        if not bool(torch.isfinite(lower).all() & torch.isfinite(upper).all()):
            raise ValueError("domain trace requires nonempty finite training inputs")
        margin = torch.maximum(
            (upper - lower) * margin_fraction, torch.full_like(lower, margin_floor),
        )
        domains.append(LayerDomain(lower - margin, upper + margin, lower, upper))
    return tuple(domains)
