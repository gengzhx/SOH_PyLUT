"""张量网络与字典 batch/output 契约之间的轻量适配。"""

from collections.abc import Mapping

from torch import Tensor, nn


class BatchInputAdapter(nn.Module):
    """取 batch[input_key] 调用网络，将预测包装为 output_key 字典。"""

    def __init__(
        self, network: nn.Module, input_key: str, output_key: str
    ) -> None:
        super().__init__()
        self.network = network
        self.input_key = input_key
        self.output_key = output_key

    def forward(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """将 [B,F] 输入适配为具名的 [B,O] 预测。"""
        return {self.output_key: self.network(batch[self.input_key])}
