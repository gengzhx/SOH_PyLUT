"""KAN 和 LUT 共用的规范活动边图及确定性归约。"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


def all_active_edges(widths: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
    """按层、目标、源顺序生成完整连接图。"""
    return tuple(
        (layer, dst, src)
        for layer, (source, target) in enumerate(zip(widths, widths[1:]))
        for dst in range(target)
        for src in range(source)
    )


def validate_active_edges(
    widths: Sequence[int], edges: Sequence[Sequence[int]],
) -> tuple[tuple[int, int, int], ...]:
    """验证边顺序、唯一性、索引范围及每条边的输入到输出可达性。"""
    canonical = tuple(tuple(edge) for edge in edges)
    if canonical != tuple(sorted(set(canonical))):
        raise ValueError("active edges must be unique and ordered by layer/destination/source")
    grouped = [[] for _ in widths[:-1]]
    for layer, dst, src in canonical:
        if not (
            0 <= layer < len(grouped)
            and 0 <= src < widths[layer]
            and 0 <= dst < widths[layer + 1]
        ):
            raise ValueError("active edge is outside the layer widths")
        grouped[layer].append((dst, src))
    reachable = set(range(widths[0]))
    for rows in grouped:
        if not rows or any(src not in reachable for _, src in rows):
            raise ValueError("active graph contains an input-unreachable branch")
        reachable = {dst for dst, _ in rows}
    connected = set(range(widths[-1]))
    for rows in reversed(grouped):
        if any(dst not in connected for dst, _ in rows):
            raise ValueError("active graph contains an output-dead branch")
        connected = {src for _, src in rows}
    return canonical


class ActiveEdgeGraph(nn.Module):
    """以 int16 源/目标索引和 int32 目标 offsets 保存一层活动图。"""

    def __init__(
        self, in_features: int, out_features: int,
        edges: Sequence[Sequence[int]],
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.edges = tuple((dst, src) for dst, src in edges)
        dst = torch.tensor([edge[0] for edge in self.edges], dtype=torch.long)
        self.register_buffer(
            "active_src", torch.tensor([edge[1] for edge in self.edges], dtype=torch.int16),
        )
        self.register_buffer("active_dst", dst.to(torch.int16))
        counts = torch.bincount(dst, minlength=out_features)
        self.register_buffer(
            "offsets", torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0))).to(torch.int32),
        )

    def reduce(self, edges: Tensor) -> Tensor:
        """将 [B,A] 边值按目标连续片段求和为 [B,O]，保留输入梯度。"""
        output = edges.new_zeros((edges.shape[0], self.out_features))
        for dst in range(self.out_features):
            start, stop = int(self.offsets[dst]), int(self.offsets[dst + 1])
            if stop > start:
                output[:, dst] = edges[:, start:stop].sum(dim=1)
        return output
