"""显式权重初始化，与 Lightning 原训练 checkpoint 恢复分离。"""

from pathlib import Path

import torch
from torch import nn

from soh_pylut.utils.io import file_hashe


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


def load_asset_model(
    manifest_path: str | Path | None,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """从自包含压缩资产 manifest.yaml 重建并初始化模型，供 Hydra/run_train 直接实例化。"""
    if manifest_path is None:
        raise ValueError("model.manifest_path must point to a model asset manifest.yaml")
    from soh_pylut.compression.artifacts import load_model_asset

    model, _ = load_model_asset(manifest_path, device=device)
    model._source_asset_sha256 = file_hashe(manifest_path)
    return model
