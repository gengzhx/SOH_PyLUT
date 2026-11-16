"""SOH 的 Sin MLP，保留普通 MLP 与 PINN 解网络的初始化差异。"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


class Sin(nn.Module):
    """逐元素正弦激活。"""

    def forward(self, value: Tensor) -> Tensor:
        return torch.sin(value)


class SinMLP(nn.Module):
    """隐藏层使用 Sin；第一个隐藏投影后不加 Dropout。

    widths 指定全部层宽，末层不加激活；仅权重采用 Xavier normal，
    bias 保留 nn.Linear 默认初始化。
    """

    def __init__(self, widths: Sequence[int], dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for index, (source, target) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(source, target))
            if index < len(widths) - 2:
                layers.append(Sin())
                if index > 0 and dropout:
                    layers.append(nn.Dropout(dropout))
        self.network = nn.Sequential(*layers)
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)

    def forward(self, value: Tensor) -> Tensor:
        """计算 [B,widths[0]] → [B,widths[-1]]。"""
        return self.network(value)


class SOHMLP(nn.Module):
    """Sin encoder + Dropout/Linear/Sin/Linear predictor。

    reset_solution=True 用于 PINN：构造后再次初始化全部 Linear 权重，
    并将全部 bias 置零；普通 MLP 保留参考的混合初始化。
    """

    def __init__(
        self,
        encoder_widths: Sequence[int],
        predictor_width: int,
        output_dim: int = 1,
        dropout: float = 0.2,
        reset_solution: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = SinMLP(encoder_widths, dropout=dropout)
        self.predictor = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(encoder_widths[-1], predictor_width),
            Sin(),
            nn.Linear(predictor_width, output_dim),
        )
        if reset_solution:
            for layer in self.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_normal_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward(self, value: Tensor) -> Tensor:
        """返回 SOH 比例预测，不额外截断到 [0,1]。"""
        return self.predictor(self.encoder(value))
