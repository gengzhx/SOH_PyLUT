"""基础训练 warmup/cosine 与参考剪枝微调的逐 epoch 学习率。"""

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    LambdaLR,
    SequentialLR,
)


def build_warmup_cosine_lr(
    optimizer: Optimizer,
    total_epochs: int,
    warmup_epochs: int = 30,
    warmup_lr: float = 0.002,
    final_lr: float = 0.0002,
) -> LRScheduler:
    """用原生 LinearLR + CosineAnnealingLR + SequentialLR 构造调度器。

    optimizer 初始 lr 需配置为峰值学习率；短 smoke 将 warmup 截断至 total_epochs。
    """
    peak_lr = optimizer.param_groups[0]["lr"]
    start_factor = warmup_lr / peak_lr
    warmup = min(warmup_epochs, total_epochs)

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=start_factor,
        end_factor=1.0,
        total_iters=max(warmup, 1),
    )
    if total_epochs <= warmup:
        # 兼容 max_epochs<=warmup_epochs 等短训练场景，避免 CosineAnnealingLR(T_max<=0)
        return warmup_scheduler

    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_epochs - warmup,
        eta_min=final_lr,
    )
    return SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup],
    )


def build_pruning_lr(
    optimizer: Optimizer, total_epochs: int, warmup_epochs: int = 30,
    warmup_lr: float = 0.0002, final_lr: float = 0.00002,
) -> LRScheduler:
    """对齐 R32 微调的 epoch-1 索引：前两轮使用 warmup 起点。

    optimizer 的 lr 是峰值；与基础训练的原生 LinearLR 配方分开，避免改变基线。
    """
    peak = optimizer.param_groups[0]["lr"]
    warmup = min(warmup_epochs, total_epochs)

    def factor(epoch: int) -> float:
        index = max(epoch - 1, 0)
        if warmup == 1:
            return warmup_lr / peak
        if index < warmup:
            return (warmup_lr + (peak - warmup_lr) * index / (warmup - 1)) / peak
        decay = total_epochs - warmup
        if decay <= 0:
            return 1.0
        return (
            final_lr + 0.5 * (peak - final_lr)
            * (1 + math.cos(math.pi * (index - warmup) / decay))
        ) / peak

    return LambdaLR(optimizer, factor)


def build_postcalibration_lr(
    optimizer: Optimizer, total_epochs: int, warmup_epochs: int = 30,
    warmup_lr: float = 0.002, final_lr: float = 0.0002,
) -> LRScheduler:
    """R32 q-only 校准也使用 epoch-1 索引，复用同一公式但采用校准配方的 LR。"""
    return build_pruning_lr(
        optimizer, total_epochs, warmup_epochs=warmup_epochs,
        warmup_lr=warmup_lr, final_lr=final_lr,
    )
