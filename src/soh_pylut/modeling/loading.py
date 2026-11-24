"""显式权重初始化，与 Lightning 原训练 checkpoint 恢复分离。"""

from pathlib import Path

import torch
from torch import nn


def initialize_model(
    model: nn.Module, weights_path: str | Path, checkpoint_prefix: str | None = None,
) -> nn.Module:
    """加载完整模型状态并返回 model；可显式消费本项目 Lightning 的 model. 前缀。

    不恢复 optimizer，不搜索 checkpoint，也不吞掉缺失/形状不符异常。
    """
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if checkpoint_prefix is not None:
        state = {
            key.removeprefix(checkpoint_prefix): value
            for key, value in state["state_dict"].items()
            if key.startswith(checkpoint_prefix)
        }
    model.load_state_dict(state, strict=True)
    return model
