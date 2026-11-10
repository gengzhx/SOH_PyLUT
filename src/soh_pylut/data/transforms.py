"""使用数据构建阶段保存的统计量进行样本变换。"""

from __future__ import annotations

from collections.abc import Mapping, Callable, Sequence
from typing import Any

import torch
from torch import Tensor

from hydra.utils import instantiate


class Compose:
    """按照列表顺序应用样本变换。"""

    def __init__(self, transforms: Sequence[Callable]) -> None:
        """接收一组输入、输出均为样本字典的变换。"""
        self.transforms = tuple(transforms)

    def __call__(
        self,
        sample: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        """将每一步的输出作为下一步的输入，返回最终样本。"""
        for transform in self.transforms:
            sample = transform(sample)

        return sample
    

def build_feature_transforms(
    transforms: Sequence[Mapping[str, Any]],
    statistics: Mapping[str, Any],
) -> Compose:
    """按配置顺序构建变换，并为声明依赖的变换注入统计量。

    Args:
        transforms: 有序的 Hydra 变换配置列表。
        statistics: 数据构建阶段保存的训练集统计量。

    Returns:
        按列表顺序执行各个变换的 Compose 实例。
    """
    instances = []

    for spec in transforms:
        options = dict(spec)

        # 这是工厂使用的配置，不传入具体变换的构造函数。
        if options.pop("use_statistics", False):
            options["statistics"] = statistics

        instances.append(
            instantiate(options, _convert_="all")
        )

    return Compose(instances)

class StandardizeFeatures:
    """使用训练集统计量标准化 x，不变换标签和样本编号。"""

    def __init__(self, statistics: Mapping[str, Any]) -> None:
        """读取已有 mean、std，不重新拟合统计量。"""
        self.mean = torch.tensor(
            statistics["mean"],
            dtype=torch.float32,
        )
        self.std = torch.tensor(
            statistics["std"],
            dtype=torch.float32,
        )

    def __call__(
        self,
        sample: Mapping[str, Tensor],
    ) -> dict[str, Tensor]:
        """返回标准化后的新样本，不原地修改输入或 Dataset 张量。"""
        return {
            **sample,
            "x": (sample["x"] - self.mean) / self.std,
        }