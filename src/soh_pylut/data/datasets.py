"""将 SyntheticAdapter 的数组转换为逐样本训练数据。"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class SyntheticDataset(Dataset[dict[str, Tensor]]):
    """读取 [sample_id, features..., target] 布局的二维数组。"""

    def __init__(
        self,
        data: np.ndarray,
        transform: (
            Callable[[dict[str, Tensor]], dict[str, Tensor]] | None
        ) = None,
    ) -> None:
        """转换数组类型，保存逐样本变换。

        Args:
            data: 形状为 [N, F + 2] 的单个划分数组。
            transform: 接收并返回样本字典的可调用对象，可为 None。
        """
        # 落盘数组为 float64，不能直接沿用到默认 float32 模型。
        self.features = torch.as_tensor(
            data[:, 1:-1],
            dtype=torch.float32,
        )
        self.targets = torch.as_tensor(
            data[:, -1:],
            dtype=torch.float32,
        )
        self.sample_ids = torch.as_tensor(
            data[:, 0],
            dtype=torch.int64,
        )
        self.transform = transform

    def __len__(self) -> int:
        """返回当前划分的样本数量。"""
        return self.features.shape[0]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """返回包含 x、y、sample_id 的样本，并应用可选变换。"""
        sample = {
            "x": self.features[index],
            "y": self.targets[index],
            "sample_id": self.sample_ids[index],
        }

        return (
            sample
            if self.transform is None
            else self.transform(sample)
        )