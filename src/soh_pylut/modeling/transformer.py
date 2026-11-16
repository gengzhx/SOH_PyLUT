"""无位置编码、以单个特征为 token 的 SOH Transformer。"""

from torch import Tensor, nn


class SOHTransformer(nn.Module):
    """标量 token 投影、TransformerEncoder、平均池化及回归头。"""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation=activation, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(d_model, output_dim)

    def forward(self, value: Tensor) -> Tensor:
        """将 [B,F] 视作 F 个标量 token，输出 [B,output_dim]。"""
        tokens = self.encoder(self.input_projection(value.unsqueeze(-1)))
        return self.head(self.pool(tokens.transpose(1, 2)).squeeze(-1))
