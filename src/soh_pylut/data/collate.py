"""将字典样本组合为 batch。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from torch.utils.data import default_collate


class DictCollator:
    """复用 PyTorch 默认批处理规则，并控制是否保留样本编号。"""

    def __init__(self, keep_sample_id: bool = True) -> None:
        """指定 batch 是否保留 sample_id 字段。"""
        self.keep_sample_id = keep_sample_id

    def __call__(
        self,
        samples,
    ) -> dict[str, Any]:
        """堆叠样本字段，返回供模型和 Task 使用的 batch 字典。"""
        batch = default_collate(samples)

        if not self.keep_sample_id:
            batch.pop("sample_id", None)

        return batch