"""单个模型输出的监督目标及分阶段评估指标。"""

from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor, nn
from torchmetrics import Metric


class OutputObjective(nn.Module):
    """根据配置选择预测和标签，计算损失并维护独立的指标状态。"""

    def __init__(
        self,
        name: str,
        target: str,
        loss_fn: nn.Module,
        loss_weight: float = 1.0,
        metrics: Mapping[str, Metric] | None = None,
    ) -> None:
        """保存监督规则，克隆 train、val、test 各自的 Metric。

        Args:
            name: 预测字典中的输出键。
            target: batch 中的标签键。
            loss_fn: 返回 batch 均值标量的损失函数。
            loss_weight: 汇总总损失时使用的权重。
            metrics: 指标名称与 TorchMetrics 实例的映射。
        """
        super().__init__()

        self.name = name
        self.target = target
        self.loss_fn = loss_fn
        self.loss_weight = loss_weight

        metric_templates = dict(metrics or {})

        # 使用带后缀的键，避免 train 与 nn.Module.train 方法重名。
        self.metrics_by_stage = nn.ModuleDict(
            {
                f"{stage}_metrics": nn.ModuleDict(
                    {
                        metric_name: metric.clone()
                        for metric_name, metric in metric_templates.items()
                    }
                )
                for stage in ("train", "val", "test")
            }
        )

    def forward(
        self,
        predictions: Mapping[str, Tensor],
        batch: Mapping[str, Tensor],
        *,
        stage: str,
    ) -> tuple[Tensor, dict[str, Metric]]:
        """计算未加权损失，更新指标并返回供 Lightning 记录的对象。

        损失保留梯度；指标使用脱离计算图的预测和标签。
        Metric 的 epoch 聚合与重置交给 Lightning 管理。
        """
        prediction = predictions[self.name]
        target = batch[self.target]

        loss = self.loss_fn(prediction, target)

        stage_metrics = self.metrics_by_stage[f"{stage}_metrics"]

        for metric in stage_metrics.values():
            metric.update(
                prediction.detach(),
                target.detach(),
            )

        return loss, dict(stage_metrics.items())