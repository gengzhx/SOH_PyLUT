"""将 Lightning 验证指标报告给 Optuna。"""

from __future__ import annotations

import optuna
from lightning.pytorch import Callback, LightningModule, Trainer


class OptunaPruningCallback(Callback):
    """在验证结束后报告指标，并按 Optuna 的决定剪枝。

    适用于单进程、每 epoch 一次验证的训练。
    不提供 DDP 剪枝协调或同一 epoch 多次验证的报告策略。
    """

    def __init__(
        self,
        *,
        trial: optuna.Trial,
        monitor: str,
    ) -> None:
        """绑定当前 trial 及 Lightning 监控指标名。"""
        super().__init__()
        self.trial = trial
        self.monitor = monitor

    def on_validation_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        """报告当前验证指标；满足剪枝条件时终止当前 trial。"""
        # Sanity check 不属于实际训练进度。
        if trainer.sanity_checking:
            return

        value = float(trainer.callback_metrics[self.monitor])
        epoch = trainer.current_epoch

        self.trial.report(
            value,
            step=epoch,
        )

        if self.trial.should_prune():
            raise optuna.TrialPruned(
                f"trial {self.trial.number} 在 epoch {epoch} 被剪枝："
                f"{self.monitor}={value}"
            )