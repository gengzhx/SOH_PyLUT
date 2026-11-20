"""后校准双池数据加载：训练电池选择、标签权限与独立原 Val，不打开 Test。"""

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
    """直接返回双池 batch；较小训练池按参考的循环索引规则补齐。

    Dataset 的长度是优化步数，不是样本数。验证池独立顺序遍历，不循环、
    不为补齐另一池而重复统计样本。
    """

    def __init__(self, pools, batch_size: int, *, training: bool, seed: int, reference: bool = False):
        self.anchors = pools.get("anchor")
        self.pools = {key: pool for key, pool in pools.items() if key != "anchor"}
        self.batch_size = batch_size
        self.training = training
        self.seed = seed
        self.reference = reference
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """仅改变批次顺序，不改变固定标签授权。"""
        self.epoch = epoch
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + epoch)
        self.orders = {
            name: (
                torch.randperm(len(pool["x1"]), generator=generator)
                if self.training else torch.arange(len(pool["x1"]))
            )
            for name, pool in self.pools.items()
        }
        if self.reference and "data" in self.orders and "physics" in self.orders:
            self.orders["physics"] = self.orders["data"]

    def __len__(self):
        return max(math.ceil(len(order) / self.batch_size) for order in self.orders.values())

    def __getitem__(self, step):
        if isinstance(step, tuple):
            epoch, step = step
            if epoch != self.epoch:
                self.set_epoch(epoch)
        batches = {}
        for name, order in self.orders.items():
            count = len(order)
            if self.training and not self.reference:
                start = step * self.batch_size % count
                indices = order[(torch.arange(min(self.batch_size, count)) + start) % count]
            else:
                indices = order[step * self.batch_size:(step + 1) * self.batch_size]
                if not len(indices):
                    continue
            batches[name] = {key: value[indices] for key, value in self.pools[name].items()}
        # 训练每步施加同一组全池锚点；验证只计算一次，不让长轨迹获得更多锚点权重。
        if self.anchors is not None and (self.training or step == 0):
            batches["anchor"] = self.anchors
        return batches


class CalibrationStepSampler(Sampler):
    """将 epoch 随索引发送到 worker，避免 persistent worker 重用上一轮顺序。"""

    def __init__(self, dataset):
        self.dataset = dataset
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        return iter((self.epoch, step) for step in range(len(self.dataset)))

    def __len__(self):
        return len(self.dataset)


class SOHCalibrationDataModule(LightningDataModule):
    """只读取 Train/Val，method 决定是否允许物化监督标签。"""

    def __init__(
        self, dataset_root: str | Path, method: str, profile: str, label_unit: str,
        label_fraction: float, validation_label_fraction: float | None, view_seed: int,
        sampling_seed: int, dataloader: Mapping[str, Any],
        train_battery_count: int | None = None, train_battery_indices: list[int] | None = None,
        battery_selection_seed: int = 0, physics_scope: str = "selected",
    ):
        super().__init__()
        self.dataset_root = Path(dataset_root)
        self.method = method
        self.profile = profile
        self.label_unit = label_unit
        self.label_fraction = label_fraction
        self.validation_label_fraction = validation_label_fraction
        self.view_seed = view_seed
        self.train_battery_count = train_battery_count
        self.train_battery_indices = train_battery_indices
        self.battery_selection_seed = battery_selection_seed
        self.physics_scope = physics_scope
        self.sampling_seed = sampling_seed
        self.options = dict(dataloader)
        self.datasets = {}
        self.manifests = {}

    def setup(self, stage: str | None = None) -> None:
        """缓存两个授权角色；正式 Test 由冻结后评价接口读取。"""
        if stage == "test":
            raise ValueError("use frozen postcalibration evaluation, not post-fit Test")
        if self.datasets:
            return
        for role, fraction in (
            ("train", self.label_fraction), ("val", self.validation_label_fraction),
        ):
            pools, manifest = read_calibration_view(
                self.dataset_root, role, method=self.method,
                label_unit=self.label_unit, label_fraction=fraction, view_seed=self.view_seed,
                train_battery_count=self.train_battery_count,
                train_battery_indices=self.train_battery_indices,
                battery_selection_seed=self.battery_selection_seed, physics_scope=self.physics_scope,
            )
            if any(len(pool["x1"]) == 0 for pool in pools.values()):
                raise ValueError(f"empty authorized {role} pool")
            self.manifests[role] = manifest
            self.datasets[role] = CalibrationBatches(
                pools, self.options[role]["batch_size"],
                training=role == "train", seed=self.sampling_seed,
                reference=(
                    self.profile == "pruning_reference" and manifest["requested_label_fraction"] == 1.0
                    and (
                        "data" not in pools or "physics" not in pools
                        or len(pools["data"]["x1"]) == len(pools["physics"]["x1"])
                    )
                ),
            )

    def export_views(self, directory: Path) -> None:
        """保存可重建视图的预算、身份及精确 mask 摘要，不复制原始训练标签。"""
        write_yaml(directory / "views.yaml", self.manifests)

    def _loader(self, role):
        options = {
            key: value for key, value in self.options.items()
            if key not in ("train", "val", "test")
        }
        sampler = CalibrationStepSampler(self.datasets[role]) if role == "train" else None
        return DataLoader(self.datasets[role], batch_size=None, sampler=sampler, **options)

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")
