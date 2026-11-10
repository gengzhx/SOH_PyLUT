"""面向字典输入输出接口的多层感知机回归模型。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from torch import Tensor, nn


class MLPRegressor(nn.Module):
    """通过配置指定输入输出字段和各层维度的 MLP。

    隐藏层采用 Linear + ReLU，输出层仅采用 Linear。
    模型只返回预测结果，不携带标签或计算监督目标。
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        output_dim: int,
        *,
        input_key: str,
        output_key: str,
    ) -> None:
        """构建回归网络。

        Args:
            input_dim: 输入特征维度。
            hidden_dims: 按顺序排列的隐藏层维度。
            output_dim: 输出维度。
            input_key: batch 中输入特征的字段名。
            output_key: 预测结果字典中的字段名。
        """
        super().__init__()

        self.input_key = input_key
        self.output_key = output_key

        layers: list[nn.Module] = []
        in_features = input_dim

        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_features, hidden_dim),
                    nn.ReLU(),
                ]
            )
            in_features = hidden_dim

        # 回归输出不加激活，避免限制预测值范围。
        layers.append(nn.Linear(in_features, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(
        self,
        batch: Mapping[str, Tensor],
    ) -> dict[str, Tensor]:
        """从 batch 提取特征并返回预测字典。

        Args:
            batch: 包含 input_key 字段的 batch，特征形状为
                [batch_size, input_dim]。

        Returns:
            以 output_key 为键、形状为
            [batch_size, output_dim] 的预测张量字典。
        """
        features = batch[self.input_key]
        predictions = self.network(features)

        return {self.output_key: predictions}