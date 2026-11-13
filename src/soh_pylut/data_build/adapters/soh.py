"""按 source.dataset 选择单个 SOH 来源，接入公共 DatasetAdapter。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .base import DatasetAdapter
from ..soh.processing import process_csv
from ..soh.schema import BatteryData, SOHDataset, SOHSplit
from ..soh.splits import create_pair_splits
from ..soh.storage import read_soh_dataset, write_soh_dataset


def _read_source(
    source: str,
    root: str | Path,
    describe: Callable[[Path], dict[str, Any]],
) -> list[BatteryData]:
    root = Path(root)
    paths = sorted(
        root.rglob("*.csv"),
        key=lambda path: path.relative_to(root).as_posix(),
    )

    return [
        process_csv(
            path,
            source_root=root,
            source=source,
            **describe(path),
        )
        for path in paths
    ]


class XJTUAdapter:
    """读取 XJTU 特征 CSV，解释批次和 2.0 Ah 容量基准。"""

    def read(self, root: str | Path) -> list[BatteryData]:
        """读取指定目录，返回统一清洗与转换后的 XJTU 轨迹。"""

        def describe(path: Path):
            return {
                "nominal_capacity_ah": 2.0,
            }

        return _read_source("XJTU", root, describe)


class HUSTAdapter:
    """读取 HUST 特征 CSV，采用 1.1 Ah 容量基准。"""

    def read(self, root: str | Path) -> list[BatteryData]:
        """读取指定目录，返回统一清洗与转换后的 HUST 轨迹。"""

        def describe(path: Path):
            return {
                "nominal_capacity_ah": 1.1,
            }

        return _read_source("HUST", root, describe)


class MITAdapter:
    """读取 MIT 日期批次，采用 1.1 Ah 容量基准。"""

    def read(self, root: str | Path) -> list[BatteryData]:
        """读取指定目录，返回统一清洗与转换后的 MIT 轨迹。"""

        def describe(path: Path):
            return {
                "nominal_capacity_ah": 1.1,
            }

        return _read_source("MIT", root, describe)


class TJUAdapter:
    """读取 TJU 子数据集，按目录名称选择容量基准。"""

    def read(self, root: str | Path) -> list[BatteryData]:
        """读取指定目录，返回统一清洗与转换后的 TJU 轨迹。"""
        capacities = {
            "Dataset_1_NCA_battery": 3.5,
            "Dataset_2_NCM_battery": 3.5,
            "Dataset_3_NCM_NCA_battery": 2.5,
        }

        def describe(path: Path):
            collection = path.parent.name
            return {
                "nominal_capacity_ah": capacities[collection],
            }

        return _read_source("TJU", root, describe)


class SOHAdapter(DatasetAdapter):
    """每次选择一个来源，复用现有 Builder 五阶段流程。"""

    def create_dataset(
        self,
        source_cfg: dict[str, Any],
        *,
        seed: int,
    ) -> SOHDataset:
        """读取 source.dataset/root，返回该来源的规范数据。"""
        adapters = {
            "XJTU": XJTUAdapter,
            "TJU": TJUAdapter,
            "MIT": MITAdapter,
            "HUST": HUSTAdapter,
        }
        dataset = source_cfg["dataset"]
        return SOHDataset(
            dataset=dataset,
            batteries=adapters[dataset]().read(source_cfg["root"]),
        )

    def create_splits(
        self,
        dataset: SOHDataset,
        split_cfg: dict[str, Any],
        *,
        seed: int,
    ) -> dict[str, SOHSplit]:
        """按 split.train/val/test 和配置 seed 分配整块电池的角色。"""
        return create_pair_splits(
            dataset,
            ratios=split_cfg,
            seed=seed,
        )

    def create_statistics(
        self,
        train_data: SOHSplit,
        statistics_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        """返回训练成员摘要，不重新拟合全轨迹归一化参数。"""
        return {
            "schema_version": "soh-build-summary-v1",
            "dataset": train_data.dataset.dataset,
            "n_train_pairs": int(len(train_data.members)),
            "n_train_batteries": len(train_data.battery_ids),
            "normalization": {
                "scope": "per-csv",
                "method": "min-max",
                "already_applied": True,
            },
        }

    def write_dataset(
        self,
        splits: dict[str, SOHSplit],
        output_root: Path,
    ) -> dict[str, Any]:
        """写 SOH 专属产物；两个公共 YAML 仍由 Builder 写入。"""
        return write_soh_dataset(splits, output_root)

    def read_dataset(self, output_root: Path) -> dict[str, Any]:
        """读取 processed 目录中的索引、元数据及数组位置。"""
        return read_soh_dataset(output_root)
