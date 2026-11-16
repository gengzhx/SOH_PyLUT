"""将六字段 SOH pair 数组接入通用 DataModule。"""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class SOHPairDataset(Dataset):
    """读取已归一化 pair，不改变划分、样本顺序或数值。

    输入为一个 split 的 pair NumPy 数组（含六核心字段及可选的 battery_index）；
    输出为同名 Tensor 字典，另加 split 内从零开始的 sample_id。它不是电池身份。
    """

    def __init__(
        self,
        data: Mapping[str, np.ndarray],
        transform: Callable[..., Any] | None = None,
    ) -> None:
        keys = [
            "x1", "x2", "y1", "y2", "cycle_index1", "cycle_index2"
        ]
        if "battery_index" in data:
            keys.append("battery_index")
        self.arrays = {
            key: torch.from_numpy(data[key])
            for key in keys
        }
        self.transform = transform

    def __len__(self) -> int:
        return self.arrays["x1"].shape[0]

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """返回一个 pair；输入为 [17]，标签为 [1]，坐标为 int64 标量。"""
        sample = {key: value[index] for key, value in self.arrays.items()}
        sample["sample_id"] = torch.tensor(index, dtype=torch.int64)
        return sample if self.transform is None else self.transform(sample)
