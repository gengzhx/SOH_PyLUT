"""以健康特征轴为卷积轴的残差一维 CNN。"""

from collections.abc import Sequence

from torch import Tensor, nn


class ResidualConvBlock(nn.Module):
    """两次 Conv/BN 与投影 shortcut，卷积 bias 保持启用。"""

    def __init__(
        self, in_channels: int, out_channels: int, stride: int, kernel_size: int
    ) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(
                in_channels, out_channels, kernel_size,
                stride=stride, padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(
                out_channels, out_channels, kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, stride=stride),
            nn.BatchNorm1d(out_channels),
        )
        self.activation = nn.ReLU()

    def forward(self, value: Tensor) -> Tensor:
        return self.activation(self.main(value) + self.shortcut(value))


class SOHCNN(nn.Module):
    """将 [B,F] 转为 [B,1,F]，残差卷积、池化后回归。"""

    def __init__(
        self,
        channels: Sequence[int],
        strides: Sequence[int],
        pool_size: int,
        kernel_size: int = 3,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(
            *[
                ResidualConvBlock(source, target, stride, kernel_size)
                for source, target, stride in zip(
                    channels, channels[1:], strides
                )
            ]
        )
        self.pool = nn.AdaptiveAvgPool1d(pool_size)
        self.head = nn.Linear(channels[-1] * pool_size, output_dim)

    def forward(self, value: Tensor) -> Tensor:
        """输入 [B,F]，输出 [B,output_dim]；不是多循环时间窗口。"""
        value = self.blocks(value.unsqueeze(1))
        return self.head(self.pool(value).flatten(1))
