"""可配置的组合损失函数。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn


class WeightedSumLoss(nn.Module):
    """对同一组预测和标签计算多个损失，并返回加权和。"""

    def __init__(
        self,
        terms: Sequence[Mapping[str, Any]],
    ) -> None:
        """注册损失模块并保存固定权重。

        Args:
            terms: 非空的损失项列表，每项包含：
                weight：该损失项的权重。
                loss_fn：已实例化、返回 batch 均值标量的损失模块。
        """
        super().__init__()

        self.loss_fns = nn.ModuleList(
            [term["loss_fn"] for term in terms]
        )
        self.weights: tuple[float, ...] = tuple(
            term["weight"] for term in terms
        )

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        """返回各项损失的加权和，保留反向传播计算图。"""
        weighted_losses: list[Tensor] = [
            weight * loss_fn(prediction, target)
            for weight, loss_fn in zip(
                self.weights,
                self.loss_fns,
            )
        ]

        return torch.stack(weighted_losses).sum()