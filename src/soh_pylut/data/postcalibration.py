"""后校准统一数据加载：返回包含 data / physics / anchor 的字典 batch。"""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Sampler

from soh_pylut.utils.io import write_yaml

from .views import read_calibration_view


class CalibrationBatches(Dataset):
    """按较大池长度定步数，较小训练池循环补齐；验证集独立顺序遍历。"""

    def __init__(self, pools: dict[str, dict[str, torch.Tensor]], batch_size: int, *, training: bool, seed: int):
        self.anchors = pools.get("anchor")
        self.pools = {k: v for k, v in pools.items() if k != "anchor"}
        self.batch_size = batch_size
        self.training = training
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
        self.orders = {
            name: (
                torch.randperm(len(pool["x1"]), generator=generator)
                if self.training else torch.arange(len(pool["x1"]))
            )
            for name, pool in self.pools.items()
        }

    def __len__(self) -> int:
        return max(math.ceil(len(order) / self.batch_size) for order in self.orders.values())

    def __getitem__(self, step):
        if isinstance(step, tuple):
            epoch, step = step
            if epoch != self.epoch:
                self.set_epoch(epoch)
        batches: dict[str, dict[str, torch.Tensor]] = {}
        for name, order in self.orders.items():
            count = len(order)
            if self.training:
                start = step * self.batch_size % count
                indices = order[(torch.arange(min(self.batch_size, count)) + start) % count]
            else:
                indices = order[step * self.batch_size:(step + 1) * self.batch_size]
                if not len(indices):
                    continue
            batches[name] = {key: value[indices] for key, value in self.pools[name].items()}
        if self.anchors is not None and (self.training or step == 0):
            batches["anchor"] = self.anchors
        return batches


class CalibrationStepSampler(Sampler):
    """将 epoch 随索引发送到 worker。"""

    def __init__(self, dataset: CalibrationBatches):
        self.dataset = dataset
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        return iter((self.epoch, step) for step in range(len(self.dataset)))

    def __len__(self) -> int:
        return len(self.dataset)


class SOHCalibrationDataModule(LightningDataModule):
    """直接匹配 configs/data/soh_postcalibration.yaml 的 DataModule。"""

    def __init__(
        self,
        dataset_root: str | Path,
        dataloader: Mapping[str, Any],
        label_fraction: float = 1.0,
        train_battery_count: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.dataset_root = Path(dataset_root)
        self.label_fraction = label_fraction
        self.train_battery_count = train_battery_count
        self.seed = seed
        self.options = dict(dataloader)
        self.datasets: dict[str, CalibrationBatches] = {}
        self.manifests: dict[str, Any] = {}

    def setup(self, stage: str | None = None) -> None:
        if stage == "test":
            raise ValueError("use frozen postcalibration evaluation, not post-fit Test")
        if self.datasets:
            return
        for role in ("train", "val"):
            pools, manifest = read_calibration_view(
                self.dataset_root,
                role,
                label_fraction=self.label_fraction,
                train_battery_count=self.train_battery_count,
                seed=self.seed,
            )
            self.manifests[role] = manifest
            self.datasets[role] = CalibrationBatches(
                pools,
                self.options[role]["batch_size"],
                training=(role == "train"),
                seed=self.seed,
            )

    def export_views(self, directory: Path) -> None:
        write_yaml(directory / "views.yaml", self.manifests)

    def _loader(self, role: str) -> DataLoader:
        options = {k: v for k, v in self.options.items() if k not in ("train", "val", "test")}
        sampler = CalibrationStepSampler(self.datasets[role]) if role == "train" else None
        return DataLoader(self.datasets[role], batch_size=None, sampler=sampler, **options)

    def train_dataloader(self) -> DataLoader:
        return self._loader("train")

    def val_dataloader(self) -> DataLoader:
        return self._loader("val")