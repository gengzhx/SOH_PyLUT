"""活动边 LUT 的坐标映射、读取和越界统计小函数。"""

import torch
from torch import Tensor

from .active_edges import ActiveEdgeGraph
from .quantization import ste_replace


def lookup_coordinates(
    value: Tensor, graph: ActiveEdgeGraph, lower: Tensor, upper: Tensor,
    resolution: int,
    *,
    compute_distance: bool = True,
    edge_input: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """由 [B,I] 输入生成 [B,A] 左索引、插值比例及实际越界距离。"""
    src = graph._src_long
    lo, hi = lower[src], upper[src]
    if edge_input is None:
        edge_input = value[:, src]
    clipped = ste_replace(edge_input, torch.maximum(torch.minimum(edge_input, hi), lo))
    if compute_distance:
        distance = torch.where(
            edge_input < lo, lo - edge_input,
            torch.where(edge_input > hi, edge_input - hi, torch.zeros_like(edge_input)),
        )
    else:
        distance = edge_input.new_empty(0)
    # 保留参考的第二次普通 clamp；端点梯度取决于 PyTorch 的 clamp 边界约定。
    position = ((clipped - lo) / (hi - lo) * float(resolution - 1)).clamp(0, resolution - 1)
    left = torch.floor(position).long().clamp(0, resolution - 2)
    fraction = position - left.to(position.dtype)
    return left, fraction, distance


def gather_endpoints(table: Tensor, left: Tensor) -> tuple[Tensor, Tensor]:
    """从 [A,R] 表按 [B,A] 索引读取左右端点，不复制 batch 维表。"""
    expanded = table.unsqueeze(0).expand(left.shape[0], -1, -1)
    pair = torch.gather(expanded, 2, torch.stack((left, left + 1), dim=-1))
    return pair[..., 0], pair[..., 1]


def clamp_statistics(distance: Tensor) -> dict[str, int | float]:
    """统计实际活动边查表次数、越界次数、比例与最大距离。"""
    count = int(torch.count_nonzero(distance).item())
    lookups = distance.numel()
    return {
        "lookup_count": lookups, "clamp_count": count,
        "clamp_fraction": count / lookups if lookups else 0.0,
        "maximum_clamp_distance": float(distance.max().item()) if lookups else 0.0,
    }
