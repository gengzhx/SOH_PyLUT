"""已有数据版本的读取、Dataset 构建及 DataLoader 生命周期管理。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hydra.utils import instantiate
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from soh_pylut.utils.io import read_yaml


class TemplateDataModule(LightningDataModule):
    """连接已有数据版本与可替换的数据组件。

    dataset 是接收 data、transform 的 Dataset 工厂。
    transform 是接收 statistics 的变换工厂，也可以为 None。
    collate 是已实例化的批处理器，也可以为 None。

    Reader 使用数据版本保存的 Adapter 配置，其 read_dataset()
    需要返回包含 split 和 statistics 的字典。
    """

    def __init__(
        self,
        dataset_root: str | Path,
        dataset: Callable[..., Dataset],
        dataloader: Mapping[str, Any],
        transform: Callable[..., Any] | None = None,
        collate: Callable[..., Any] | None = None,
    ) -> None:
        """保存数据位置、组件及加载配置，不在构造阶段读取数据。"""
        super().__init__()

        self.dataset_root = Path(dataset_root)
        self._dataset_factory = dataset
        self._transform_factory = transform
        self._collate = collate
        self._dataloader_cfg = dict(dataloader)
        self._datasets: dict[str, Dataset] = {}

    def setup(self, stage: str | None = None) -> None:
        """首次读取已有数据并构建三个划分，后续阶段复用结果。

        当前 Reader 一次返回 train、val、test，因此统一构建并缓存，
        不随 fit、validate、test 阶段重复读取或拟合统计量。
        """
        if self._datasets:
            return

        manifest = read_yaml(self.dataset_root / "dataset.yaml")

        # 数据格式由版本对应的 Adapter 解释，不在通用模块中硬编码。
        adapter = instantiate(
            manifest["build_config"]["adapter"],
            _convert_="all",
        )
        payload = adapter.read_dataset(self.dataset_root)

        transform = (
            None
            if self._transform_factory is None
            else self._transform_factory(
                statistics=payload["statistics"],
            )
        )

        self._datasets = {
            split: self._dataset_factory(
                data=data,
                transform=transform,
            )
            for split, data in payload["split"].items()
        }

    def train_dataloader(self) -> DataLoader:
        """返回配置指定的训练 DataLoader。"""
        return self._make_dataloader("train")

    def val_dataloader(self) -> DataLoader:
        """返回配置指定的验证 DataLoader。"""
        return self._make_dataloader("val")

    def test_dataloader(self) -> DataLoader:
        """返回配置指定的测试 DataLoader。"""
        return self._make_dataloader("test")

    def _make_dataloader(self, split: str) -> DataLoader:
        # 公共资源参数与划分参数分开配置，划分参数优先。
        options = {
            name: value
            for name, value in self._dataloader_cfg.items()
            if name not in ("train", "val", "test")
        }
        options.update(self._dataloader_cfg[split])

        return DataLoader(
            dataset=self._datasets[split],
            collate_fn=self._collate,
            **options,
        )