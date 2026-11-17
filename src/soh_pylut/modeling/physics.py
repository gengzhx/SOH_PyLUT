"""PINN/PIKAN 共用的解网络、动力学网络容器。"""

from collections.abc import Mapping

from torch import Tensor, nn


class PhysicsSOHModel(nn.Module):
    """按配置组合两个网络；预测只调用 solution_u。

    动力学网络由物理 Task 消费，模型自身不计算输入梯度或损失。
    freeze_dynamics 只冻结其参数，不关闭对动力学输入的自动微分。
    """

    def __init__(
        self,
        solution_u: nn.Module,
        dynamical_F: nn.Module,
        input_key: str,
        output_key: str,
        freeze_dynamics: bool = False,
    ) -> None:
        super().__init__()
        self.solution_u = solution_u
        self.dynamical_F = dynamical_F
        if freeze_dynamics:
            self.dynamical_F.requires_grad_(False)
        self.input_key = input_key
        self.output_key = output_key

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """从当前端点 [B,F] 返回具名的 [B,1] SOH 预测。"""
        return {self.output_key: self.solution_u(batch[self.input_key])}
