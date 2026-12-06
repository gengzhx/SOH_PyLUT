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
        src = torch.tensor([edge[1] for edge in self.edges], dtype=torch.long)
        self.register_buffer("active_src", src.to(torch.int16))
        self.register_buffer("active_dst", dst.to(torch.int16))
        counts = torch.bincount(dst, minlength=out_features)
        offsets = torch.cat((torch.zeros(1, dtype=torch.long), counts.cumsum(0))).to(torch.int32)
        self.register_buffer("offsets", offsets)
        self._init_reduction_plan(offsets)

    def _init_reduction_plan(self, offsets: Tensor) -> None:
        device = offsets.device
        src_long = self.active_src.to(device=device, dtype=torch.long)
        dst_long = self.active_dst.to(device=device, dtype=torch.long)
        self.register_buffer("_src_long", src_long, persistent=False)
        self.register_buffer("_dst_long", dst_long, persistent=False)
        selector = torch.zeros(self.in_features, len(src_long), device=device, dtype=torch.float32)
        if len(src_long):
            selector[src_long, torch.arange(len(src_long), device=device)] = 1.0
        self.register_buffer("_src_selector", selector, persistent=False)
        raw = [int(v) for v in offsets.detach().cpu().tolist()]
        counts = [b - a for a, b in zip(raw[:-1], raw[1:])]
        max_deg = max(counts, default=0)
        if max_deg > 0 and min(counts) == max_deg:
            self._uniform_degree: int | None = max_deg
            self.register_buffer("_gather_idx", None, persistent=False)
        else:
            self._uniform_degree = None
            pad_slot = raw[-1]
            idx: list[int] = []
            for a, b in zip(raw[:-1], raw[1:]):
                idx.extend(range(a, b))
                idx.extend([pad_slot] * (max_deg - (b - a)))
            self._max_degree = max_deg
            self.register_buffer(
                "_gather_idx",
                torch.tensor(idx, dtype=torch.long, device=device),
                persistent=False,
            )

    def gather_from_source(self, value: Tensor) -> Tensor:
        """按活动源索引读取 [B,A]；CUDA float32 走稠密 GEMM 避免反向原子 scatter 竞争。"""
        if value.is_cuda and value.dtype == torch.float32:
            return value @ self._src_selector
        return value[:, self._src_long]

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._init_reduction_plan(self.offsets)

    def reduce(self, edges: Tensor) -> Tensor:
        """将 [B,A] 边值按目标连续片段求和为 [B,O]，保留输入梯度且不使用原子 scatter。"""
        if self._uniform_degree is not None:
            return edges.reshape(edges.shape[0], self.out_features, self._uniform_degree).sum(dim=2)
        if self._max_degree == 0:
            return edges.new_zeros((edges.shape[0], self.out_features))
        padded = torch.cat((edges, edges.new_zeros((edges.shape[0], 1))), dim=1)
        return padded[:, self._gather_idx].reshape(
            edges.shape[0], self.out_features, self._max_degree
        ).sum(dim=2)
