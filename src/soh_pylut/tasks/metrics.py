"""训练与离线评价共用的样本级 SOH 回归统计。"""

import torch
from torch import Tensor
from torchmetrics import Metric


class SOHRegressionMetric(Metric):
    """以 float64 累计全部标量标签，返回一个配置指定的统计量。

    metric 为 mae/mape/mse/rmse/count。MAPE 使用比例单位及 float64
    epsilon 分母，与参考 sklearn 口径一致；RMSE 在全局 MSE 后开根号。
    """

    full_state_update = False
    is_differentiable = False
    higher_is_better = False

    def __init__(self, metric: str) -> None:
        super().__init__()
        self.metric = metric
        for name in ("absolute_error", "squared_error", "relative_error"):
            self.add_state(
                name, default=torch.tensor(0.0, dtype=torch.float64),
                dist_reduce_fx="sum",
            )
        self.add_state(
            "count", default=torch.tensor(0, dtype=torch.int64),
            dist_reduce_fx="sum",
        )

    def update(self, prediction: Tensor, target: Tensor) -> None:
        """累计同形状预测和标签的误差，不保留计算图。"""
        prediction = prediction.detach().to(torch.float64)
        target = target.detach().to(torch.float64)
        error = prediction - target
        self.absolute_error += error.abs().sum()
        self.squared_error += error.square().sum()
        self.relative_error += (
            error.abs() / target.abs().clamp_min(torch.finfo(torch.float64).eps)
        ).sum()
        self.count += target.numel()

    def compute(self) -> Tensor:
        """返回全体样本上的标量；count 是当前评价实际消费的标签数。"""
        mse = self.squared_error / self.count
        return {
            "mae": self.absolute_error / self.count,
            "mape": self.relative_error / self.count,
            "mse": mse,
            "rmse": mse.sqrt(),
            "count": self.count,
        }[self.metric]
