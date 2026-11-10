# src/soh_pylut/data_build/adapters/base.py
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class DatasetAdapter(ABC): #ABC：让这个类具备抽象基类的机制。
    @abstractmethod #用来把方法标记为抽象方法：基类规定需要哪些功能，具体实现交给子类；子类没有实现全部抽象方法，就不能创建实例。
    def create_dataset(
        self, source_cfg: dict[str, Any], *, seed: int
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def create_splits(
        self, dataset: Any, split_cfg: dict[str, Any], *, seed: int
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def create_statistics(
        self, train_data: Any, statistics_cfg: dict[str, Any]
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def write_dataset(
        self, splits: dict[str, Any], output_root: Path
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def read_dataset(self, output_root: Path) -> dict[str, Any]:
        raise NotImplementedError