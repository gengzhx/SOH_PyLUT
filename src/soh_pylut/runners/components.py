"""训练组件的实例化与依赖注入。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hydra.utils import instantiate
from lightning.pytorch import LightningDataModule, LightningModule
from torch import nn

from soh_pylut.runtime.context import RunContext


def build_datamodule(
    cfg: Mapping[str, Any],
    *,
    run: RunContext,
) -> LightningDataModule:
    """根据数据配置创建 DataModule。

    Args:
        cfg: 已解析的 data 配置，包含 DataModule 及其子组件配置。
        run: 运行上下文，用于将数据目录解析为仓库根目录下的路径。

    Returns:
        尚未执行数据准备和 setup 的 DataModule 实例。
    """
    dataset_root = (run.root / cfg["dataset_root"]).resolve()

    return instantiate(
        dict(cfg),
        dataset_root=str(dataset_root),
        _convert_="all",
    )

def build_model(
    cfg: Mapping[str, Any],
    *,
    run: RunContext | None = None,
) -> nn.Module:
    """根据 model 配置创建模型。

    Args:
        cfg: 已解析的模型配置，包含 _target_ 和模型构造参数。
        run: 可选运行上下文，用于将资产/权重相对路径解析到仓库根目录下。

    Returns:
        实例化后的模型，不包含训练循环和优化器。
    """
    resolved = dict(cfg)
    if run is not None:
        for key in ("manifest_path", "weights_path"):
            value = resolved.get(key)
            if value:
                path = Path(value)
                if not path.is_absolute():
                    resolved[key] = str((run.root / path).resolve())
    return instantiate(
        resolved,
        _convert_="all",
    )


def build_task(
    cfg: Mapping[str, Any],
    *,
    model: nn.Module,
) -> LightningModule:
    """根据 task 配置创建 Task，并注入已有模型。

    Args:
        cfg: 已解析的任务配置，包含监督目标和优化组件配置。
        model: 已由 build_model 创建的模型实例。

    Returns:
        绑定模型和任务组件的 LightningModule。
    """
    return instantiate(
        dict(cfg),
        model=model,
        _convert_="all",
    )