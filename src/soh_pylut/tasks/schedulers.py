"""使用 PyTorch 原生调度器组合线性 warmup 与余弦退火。"""

from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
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
