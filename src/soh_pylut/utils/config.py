"""配置转换、打补丁（Patching）和展平的辅助函数。"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from omegaconf import DictConfig, ListConfig, OmegaConf
from hydra import compose, initialize_config_dir

EXPERIMENT_PATCHABLE_PREFIXES = ("data", "model", "task", "trainer", "optimizer", "lr_schedule")
EXPERIMENT_PROTECTED_PREFIXES = (
    "run.id",
    "job_id",
    "artifacts",
    "evaluation",
    "scheduler",
    "registry",
    "manifests",
)


def to_container(value: Any, *, resolve: bool = True) -> Any:
    """在需要时将 OmegaConf 容器解析为纯 Python 数据类型。

    Args:
        value: 要解析的值，可能为 OmegaConf 容器或普通值。
        resolve: 是否解析 OmegaConf 插值；矩阵组合期间设为 False。

    Returns:
        解析后的普通 Python 值。
    """
    if isinstance(value, (DictConfig, ListConfig)): #如果 value 是 OmegaConf 的配置对象，就将它转换成普通 Python 字典或列表并返回。
        return OmegaConf.to_container(value, resolve=resolve) #递归转换配置中的容器
    return value


def to_plain_dict(value: Any, *, resolve: bool = True) -> dict[str, Any]:
    """将映射（Mapping）配置返回为纯 Python 字典。

    Args:
        value: 映射配置对象。
        resolve: 是否解析 OmegaConf 插值，默认保持原有行为。

    Returns:
        纯 Python 字典。

    Raises:
        TypeError: 如果解析后的对象不是字典类型。
    """
    data = to_container(value, resolve=resolve)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping config, got {type(data).__name__}")
    return data


def compose_config(
    config_dir: str | Path,
    *,
    config_name: str,
    overrides: Sequence[str] = (),
) -> DictConfig:
    """从配置目录组合指定的 Hydra 主配置。

    Args:
        config_dir: 配置搜索目录。
        config_name: 主配置名称，例如 training/synthetic_mlp。
        overrides: Hydra 参数覆盖或组件选择表达式。

    Returns:
        完成组合但尚未解析插值的 DictConfig。
    """
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(Path(config_dir).resolve()),
    ):
        return compose(
            config_name=config_name,
            overrides=list(overrides),
        )

class ContractError(ValueError):
    """An executable field or frozen contract is not supported."""