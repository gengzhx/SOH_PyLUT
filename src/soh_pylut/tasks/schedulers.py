"""SOH 参考训练的逐 epoch warmup/cosine 学习率。"""

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class WarmupCosineLR(LRScheduler):
    """线性 warmup 后 cosine，保留参考在 epoch 结束后推进的偏移。

    total_epochs 为配置预算而非实际早停长度。初始和第二个训练 epoch
    都使用 optimizer 初始 LR；短 smoke 将 warmup 长度缩至预算。
    """

    def __init__(
        self,
        optimizer: Optimizer,
        total_epochs: int,
        warmup_epochs: int = 30,
        peak_lr: float = 0.01,
        final_lr: float = 0.0002,
        last_epoch: int = -1,
    ) -> None:
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.peak_lr = peak_lr
        self.final_lr = final_lr
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float]:
        """返回各参数组本轮 LR；预算后的末次 step 保持最后训练 LR。"""
        epoch = min(self.last_epoch, self.total_epochs - 1)
        position = max(epoch - 1, 0)
        warmup = min(self.warmup_epochs, self.total_epochs)
        if warmup == 1:
            return list(self.base_lrs)
        if position < warmup:
            return [
                initial + (self.peak_lr - initial) * position / (warmup - 1)
                for initial in self.base_lrs
            ]
        decay = self.total_epochs - warmup
        rate = self.final_lr + 0.5 * (self.peak_lr - self.final_lr) * (
            1 + math.cos(math.pi * (position - warmup) / decay)
        )
        return [rate for _ in self.base_lrs]
