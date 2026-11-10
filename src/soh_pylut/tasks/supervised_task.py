"""基于字典预测和可配置 Objective 的通用监督学习 Task。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any,cast

import torch
from lightning.pytorch import LightningModule
from torch import Tensor, nn
from torch.optim import Optimizer
from torchmetrics import Metric

from soh_pylut.tasks.objectives import OutputObjective


class SupervisedTask(LightningModule):
    """连接模型、监督目标及优化过程，使用 Lightning 自动优化。"""

    def __init__(
        self,
        model: nn.Module,
        outputs: Sequence[OutputObjective],
        optimizer: Callable[..., Optimizer],
        lr_schedule: Mapping[str, Any] | None = None,
    ) -> None:
        """注册训练组件并保存优化工厂。

        Args:
            model: 接收 batch 并返回预测字典的模型。
            outputs: 非空的输出监督规则序列。
            optimizer: 等待绑定 params 的优化器工厂。
            lr_schedule: 包含 scheduler 工厂与 Lightning 调用策略
                的映射；None 表示不使用调度器。
        """
        super().__init__()

        self.model = model
        self.outputs = nn.ModuleList(outputs)

        self._optimizer_factory = optimizer
        self._lr_schedule = (
            None if lr_schedule is None else dict(lr_schedule)
        )

    def forward(
        self,
        batch: Mapping[str, Tensor],
    ) -> dict[str, Tensor]:
        """返回模型完整的预测字典，不过滤未配置监督的输出。"""
        return self.model(batch)

    def training_step(
        self,
        batch: Mapping[str, Tensor],
        batch_idx: int,
    ) -> Tensor:
        """返回加权总损失，由 Lightning 执行反向传播和参数更新。"""
        return self._shared_step(batch, stage="train")

    def validation_step(
        self,
        batch: Mapping[str, Tensor],
        batch_idx: int,
    ) -> None:
        """计算并记录验证损失及指标。"""
        self._shared_step(batch, stage="val")

    def test_step(
        self,
        batch: Mapping[str, Tensor],
        batch_idx: int,
    ) -> None:
        """计算并记录测试损失及指标。"""
        self._shared_step(batch, stage="test")

    def _shared_step(
        self,
        batch: Mapping[str, Tensor],
        *,
        stage: str,
    ) -> Tensor:
        predictions = self(batch) 

        # 各监督目标约定共享首维 batch 大小，不依赖具体的 x/y 字段名。
        batch_size = batch[self.outputs[0].target].shape[0]

        log_options = {
            "on_step": False,
            "on_epoch": True,
            "batch_size": batch_size,
            "sync_dist": True,
        }

        weighted_losses: list[Tensor] = []

        for objective in self.outputs:
            loss, metrics = objective(
                predictions,
                batch,
                stage=stage,
            )
            weighted_losses.append(objective.loss_weight * loss)

            values: dict[str, Tensor | Metric] = {
                f"{stage}/{objective.name}/loss": loss,
            }
            values.update(
                {
                    f"{stage}/{objective.name}/{metric_name}": metric
                    for metric_name, metric in metrics.items()
                }
            )

            self.log_dict(values, **log_options)

        total_loss = torch.stack(weighted_losses).sum() #出于性能优化考虑，使用pytorch的sum函数，这样计算速度更快

        # 保持 val_loss 的固定名称，供 checkpoint 和 early stopping 监控。
        self.log(
            f"{stage}_loss",
            total_loss,
            prog_bar=True,
            **log_options,
        )

        return total_loss

    def configure_optimizers(self) -> Optimizer | dict[str, Any]:
        """绑定可训练参数，并返回 Lightning 所需的优化配置。"""
        optimizer = self._optimizer_factory(params=self.parameters())

        if self._lr_schedule is None:
            return optimizer

        schedule_options = dict(self._lr_schedule)
        scheduler_factory = schedule_options.pop("scheduler")
        scheduler = scheduler_factory(optimizer=optimizer)

        # interval、frequency、monitor 等属于 Lightning，
        # 不作为参数传入 PyTorch scheduler 的构造函数。
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                **schedule_options,
            },
        }