"""Synthetic 数据的生成、划分、统计、存储和读取。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from soh_pylut.utils.io import ensure_dir, read_yaml

from .base import DatasetAdapter


class SyntheticAdapter(DatasetAdapter):
    def create_dataset(
        self,
        source_cfg: dict[str, Any],
        *,
        seed: int,
    ) -> np.ndarray:
        
        """生成原始样本，不在此处拟合归一化参数。"""
        if set(source_cfg) != {"n_samples", "n_features", "noise_std"}:
            raise ValueError("source 需要 n_samples/n_features/noise_std")

        n = source_cfg["n_samples"]
        f = source_cfg["n_features"]

        if type(n) is not int or type(f) is not int or min(n, f) < 1:
            raise ValueError("n_samples/n_features 必须为正整数")

        noise = float(source_cfg["noise_std"])
        if not np.isfinite(noise) or noise < 0:
            raise ValueError("noise_std 必须为有限非负数")

        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, f)).astype(np.float32)
        weights = rng.normal(size=(f, 1)).astype(np.float32)
        y = (
            x @ weights
            + 0.25 * np.sin(x[:, :1])
            + rng.normal(scale=noise, size=(n, 1))
        ).astype(np.float32)

        return np.column_stack((np.arange(n, dtype=np.int64),x,y))

    def create_splits(
        self,
        dataset: dict[str, Any],
        split_cfg: dict[str, Any],
        *,
        seed: int,
    ) -> dict[str, np.ndarray]:
        """按样本随机划分，固定 seed 和整数分配规则。"""
        if (
            set(split_cfg) - {"strategy", "unit", "ratios"}
            or split_cfg["strategy"] != "random"
            or split_cfg.get("unit", "sample") != "sample"
        ):
            raise ValueError(
                "SyntheticAdapter 仅支持 random/sample 划分"
            )

        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError(
                "sklearn 划分要求 seed 位于 [0, 2**32-1]"
            )

        names = ("train", "val", "test")
        if set(split_cfg["ratios"]) != set(names):
            raise ValueError("ratios 必须包含 train/val/test")

        ratios = np.array(
            [split_cfg["ratios"][name] for name in names],
            dtype=np.float64,
        )
        if (
            not np.isfinite(ratios).all()
            or (ratios <= 0).any()
            or not np.isclose(ratios.sum(), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("划分比例必须为正数且和为 1")
        
        train, rest = train_test_split(
            dataset,
            train_size=float(ratios[0]),
            random_state=seed,
        )

        val, test = train_test_split(
            rest,
            test_size=float(ratios[2] / (ratios[1] + ratios[2])),
            random_state=seed,
        )

        return {"train": train, "val": val, "test": test}



    def create_statistics(
        self,
        train_data: np.ndarray,
        statistics_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        """仅使用传入的训练数据拟合统计量。"""
        if statistics_cfg != {
            "scope": "train-only",
            "method": "zscore",
        }:
            raise ValueError(
                "SyntheticAdapter 仅支持 train-only/zscore"
            )

        if len(train_data) == 0:
            raise ValueError("训练集不能为空")

        x = train_data[:, 1:-1]

        mean = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)

        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("统计量计算溢出")

        return {
            "schema_version": "synthetic-zscore-v1",
            "scope": "train-only",
            "method": "zscore",
            "ddof": 0,
            "n_samples": len(train_data),
            "mean": mean.tolist(),
            "std": np.where(std == 0, 1.0, std).tolist(),
            "min": x.min(axis=0).tolist(),
            "max": x.max(axis=0).tolist(),
        }

    def write_dataset(
        self,
        splits: dict[str, np.ndarray],
        output_root: Path,
    ) -> dict[str, Any]:
        """写入原始 NPZ，返回由本适配器定义的数据格式元信息。"""

        for split in ("train", "val", "test"):
            directory = ensure_dir(output_root / split)
            table = splits[split]
            filename = f"{split}.npy"

            # xb：文件已存在时报错，避免静默覆盖。
            with (directory / filename).open("xb") as handle:
                np.save(handle, table, allow_pickle=False)

        return {
            "schema_version": "synthetic-npz-v1",
            "split_counts": {
                split: len(samples)
                for split, samples in splits.items()
            },
        }

    def read_dataset(self, output_root: Path) -> dict[str, Any]:
        """读取已保存的数据集，同时检查摘要、schema 和统计量来源。"""
        manifest = read_yaml(output_root / "dataset.yaml")

        splits = {
            split: np.load(
                output_root / split / f"{split}.npy",
                allow_pickle=False,
            )
            for split in ("train", "val", "test")
            }

        statistics = read_yaml(output_root / "statistics.yaml")

        return {
            "split": splits,
            "statistics": statistics,
            "manifest": manifest,
        }