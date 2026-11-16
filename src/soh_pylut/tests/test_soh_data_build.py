"""单来源 SOH 构建、PIKAN 数值处理和公共 Builder 接入测试。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

from soh_pylut.data_build.adapters import soh
from soh_pylut.data_build.builder import build_dataset_version
from soh_pylut.data_build.processing import process_csv
from soh_pylut.data_build.schema import FEATURE_COLUMNS
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _write_csv(path: Path, nominal_capacity: float, rows: int = 40) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    position = np.arange(rows, dtype=np.float64)
    frame = pd.DataFrame(
        {
            column: index + 1.0 + (index + 1) * 0.01 * position
            for index, column in enumerate(FEATURE_COLUMNS)
        }
    )
    frame["capacity"] = nominal_capacity * (0.99 - 0.001 * position)
    frame.to_csv(path, index=False)
    return frame


@pytest.fixture
def source_roots(tmp_path):
    specifications = {
        "XJTU": [
            ("2C_battery-1.csv", 2.0),
            ("3C_battery-2.csv", 2.0),
            ("RW_battery-3.csv", 2.0),
            ("R2.5_battery-4.csv", 2.0),
            ("R3_battery-5.csv", 2.0),
            ("Sim_satellite_battery-6.csv", 2.0),
        ],
        "HUST": [(f"1-{index}.csv", 1.1) for index in range(1, 7)],
        "MIT": [
            ("2017-05-12/2017-05-12_battery-1.csv", 1.1),
            ("2018-04-12/2018-04-12_battery-5.csv", 1.1),
            ("2017-05-12/2017-05-12_battery-2.csv", 1.1),
            ("2017-06-30/2017-06-30_battery-3.csv", 1.1),
            ("2017-06-30/2017-06-30_battery-4.csv", 1.1),
            ("2018-04-12/2018-04-12_battery-6.csv", 1.1),
        ],
        "TJU": [
            ("Dataset_1_NCA_battery/CY25-025_1-#1.csv", 3.5),
            ("Dataset_2_NCM_battery/CY25-05_1-#1.csv", 3.5),
            ("Dataset_3_NCM_NCA_battery/CY25-05_2-#1.csv", 2.5),
            ("Dataset_1_NCA_battery/CY25-025_1-#2.csv", 3.5),
            ("Dataset_2_NCM_battery/CY25-05_1-#2.csv", 3.5),
            ("Dataset_3_NCM_NCA_battery/CY25-05_2-#2.csv", 2.5),
        ],
    }
    roots = {}
    for dataset, files in specifications.items():
        root = tmp_path / "data" / "raw" / dataset
        for index, (relative, capacity) in enumerate(files):
            _write_csv(root / relative, capacity, rows=40 + 7 * index)
        roots[dataset] = root
    return roots


@pytest.fixture
def many_xjtu_batteries(source_roots):
    root = source_roots["XJTU"]
    for index in range(7, 21):
        _write_csv(root / f"2C_battery-{index}.csv", 2.0, rows=30 + index)
    return soh.SOHAdapter().create_dataset(
        {"dataset": "XJTU", "root": str(root)}, seed=42
    )


def _user_config() -> dict:
    cfg = compose_config(
        REPOSITORY_ROOT / "configs",
        config_name="build_dataset",
        overrides=["dataset_build=XJTU"],
    )
    return to_plain_dict(cfg)["dataset_build"]


def test_user_xjtu_group_composes_without_old_four_source_fields():
    cfg = _user_config()
    assert cfg["source"] == {"dataset": "XJTU", "root": "data/interim/XJTU_data"}
    assert cfg["split"] == {"train": 0.8, "val": 0.1, "test": 0.1}
    assert cfg["seed"] == 42
    assert cfg["output_root"] == f"data/processed/{cfg['version']}"


@pytest.mark.parametrize("dataset", ["XJTU", "HUST", "MIT", "TJU"])
def test_adapter_dispatches_only_requested_source(dataset, source_roots, monkeypatch):
    classes = {
        "XJTU": soh.XJTUAdapter,
        "HUST": soh.HUSTAdapter,
        "MIT": soh.MITAdapter,
        "TJU": soh.TJUAdapter,
    }

    def unexpected_read(self, root):
        raise AssertionError("不应读取其他类型的数据集")

    for name, adapter_class in classes.items():
        if name != dataset:
            monkeypatch.setattr(adapter_class, "read", unexpected_read)

    result = soh.SOHAdapter().create_dataset(
        {"dataset": dataset, "root": str(source_roots[dataset])}, seed=42
    )
    assert result.dataset == dataset
    assert len(result.batteries) == 6
    assert all(battery.x.dtype == np.float32 for battery in result.batteries)
    assert all(battery.y.dtype == np.float32 for battery in result.batteries)
    for battery in result.batteries:
        np.testing.assert_allclose(battery.y[0, 0], 0.99)


def test_processing_filters_measurements_and_preserves_cycle_gaps(tmp_path):
    path = tmp_path / "2C_battery-1.csv"
    frame = _write_csv(path, 2.0)
    frame.loc[4, "voltage entropy"] = -np.inf
    frame.loc[7, "capacity"] = np.nan
    frame.loc[14, "voltage mean"] = 10_000.0
    frame.loc[19, "capacity"] = 10_000.0
    frame.to_csv(path, index=False)

    result = process_csv(
        path, source_root=tmp_path, source="XJTU",
        nominal_capacity_ah=2.0,
    )

    # 参考的逐列规则仍适用，但按本项目约定不对循环位置做异常判定。
    reference = pd.read_csv(path)
    reference.insert(len(reference.columns) - 1, "cycle index", np.arange(len(reference)))
    reference = reference.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    outliers = set()
    for column in [*FEATURE_COLUMNS, "capacity"]:
        series = reference[column]
        hits = (series < series.mean() - 3 * series.std()) | (
            series > series.mean() + 3 * series.std()
        )
        outliers.update(reference.index[hits])
    reference = reference.drop(list(outliers)).reset_index(drop=True)
    features = reference.iloc[:, :-1]
    expected_x = 2 * (features - features.min()) / (features.max() - features.min()) - 1

    np.testing.assert_array_equal(result.x, expected_x.to_numpy(dtype=np.float32))
    np.testing.assert_array_equal(
        result.y, (reference["capacity"].to_numpy() / 2.0).astype(np.float32)[:, None]
    )
    np.testing.assert_array_equal(result.cycle_index, reference["cycle index"])
    assert not {4, 7, 14, 19} & set(result.cycle_index)
    assert np.any(np.diff(result.cycle_index) > 1)


def test_cycle_index_outlier_does_not_remove_valid_measurements(tmp_path):
    path = tmp_path / "2C_battery-1.csv"
    frame = _write_csv(path, 2.0, rows=201)
    frame.loc[:, :] = np.nan
    kept_rows = np.r_[np.arange(30), 200]
    measurement_rank = np.arange(len(kept_rows), dtype=np.float64)
    for index, column in enumerate(FEATURE_COLUMNS):
        frame.loc[kept_rows, column] = index + 1.0 + (index + 1) * 0.01 * measurement_rank
    frame.loc[kept_rows, "capacity"] = 2.0 * (0.99 - 0.001 * measurement_rank)
    frame.to_csv(path, index=False)

    # 最后的循环位置超过 3σ，但真实测量列均为平滑、正常的序列。
    assert kept_rows[-1] > kept_rows.mean() + 3 * kept_rows.std(ddof=1)
    result = process_csv(
        path, source_root=tmp_path, source="XJTU",
        nominal_capacity_ah=2.0,
    )
    np.testing.assert_array_equal(result.cycle_index, kept_rows)
    assert len(result.cycle_index) == 31
    assert result.x[-1, -1] == 1.0


@pytest.mark.parametrize(
    "ratios,seed",
    [
        ({"train": 0.8, "val": 0.1, "test": 0.1}, 42),
        ({"train": 0.64, "val": 0.16, "test": 0.2}, 420),
        ({"train": 0.6, "val": 0.2, "test": 0.2}, 17),
    ],
)
def test_splits_isolate_whole_batteries_and_honor_config(many_xjtu_batteries, ratios, seed):
    adapter = soh.SOHAdapter()
    dataset = many_xjtu_batteries
    splits = adapter.create_splits(dataset, ratios, seed=seed)
    total = sum(len(battery.x) - 1 for battery in dataset.batteries)
    assert sum(len(split.members) for split in splits.values()) == total

    battery_ids = sorted({battery.battery_id for battery in dataset.batteries})
    expected_train, remaining = train_test_split(
        battery_ids, train_size=ratios["train"] / sum(ratios.values()),
        random_state=seed,
    )
    expected_val, expected_test = train_test_split(
        remaining, test_size=ratios["test"] / (ratios["val"] + ratios["test"]),
        random_state=seed,
    )
    expected_groups = {
        "train": expected_train, "val": expected_val, "test": expected_test,
    }
    for role, split in splits.items():
        assert split.battery_ids == tuple(expected_groups[role])
        expected_count = sum(
            len(battery.x) - 1
            for battery in dataset.batteries
            if battery.battery_id in split.battery_ids
        )
        assert len(split.members) == expected_count
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not set(splits[left].battery_ids) & set(splits[right].battery_ids)

    repeated = adapter.create_splits(dataset, ratios, seed=seed)
    for role in splits:
        np.testing.assert_array_equal(splits[role].members, repeated[role].members)
    combined = np.concatenate([split.members for split in splits.values()])
    np.testing.assert_array_equal(np.sort(combined), np.arange(total))


def test_multiple_trajectories_of_same_battery_stay_together(many_xjtu_batteries):
    dataset = many_xjtu_batteries
    battery_id = dataset.batteries[0].battery_id
    dataset.batteries[1] = replace(dataset.batteries[1], battery_id=battery_id)
    splits = soh.SOHAdapter().create_splits(
        dataset, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=42
    )
    assert sum(battery_id in split.battery_ids for split in splits.values()) == 1
    owner_split = next(
        split for split in splits.values() if battery_id in split.battery_ids
    )
    expected_count = sum(
        len(battery.x) - 1
        for battery in dataset.batteries
        if battery.battery_id in owner_split.battery_ids
    )
    assert len(owner_split.members) == expected_count


def test_too_few_batteries_never_fall_back_to_pair_splitting(many_xjtu_batteries):
    dataset = replace(many_xjtu_batteries, batteries=many_xjtu_batteries.batteries[:2])
    with pytest.raises(ValueError):
        soh.SOHAdapter().create_splits(
            dataset, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=42
        )


@pytest.mark.parametrize("dataset", ["XJTU", "HUST", "MIT", "TJU"])
def test_single_dataset_build_roundtrip(tmp_path, source_roots, dataset, monkeypatch):
    cfg = deepcopy(_user_config())
    cfg["name"] = f"{dataset}_fixture"
    cfg["version"] = f"{dataset.lower()}_fixture_v001"
    cfg["output_root"] = f"data/processed/{cfg['version']}"
    cfg["source"] = {"dataset": dataset, "root": str(source_roots[dataset])}

    result = build_dataset_version(cfg, root=tmp_path)
    output = Path(result["dataset_root"])
    assert result["status"] == "success"
    for removed in (
        "split_views",
        "arrays",
        "batteries.csv",
        "cleaning_report.csv",
        "normalization.yaml",
        "pairs.csv",
        "samples.csv",
        "source_manifest.yaml",
        "schema.yaml",
    ):
        assert not (output / removed).exists()
    manifest = read_yaml(output / "dataset.yaml")
    assert manifest["build_config"]["source"] == cfg["source"]
    assert set(manifest["content_sha256"]) == {
        "statistics.yaml",
        "train/train.npz",
        "val/val.npz",
        "test/test.npz",
    }

    def unexpected_processing(*args, **kwargs):
        raise AssertionError("read_dataset 不应再次处理原始 CSV")

    monkeypatch.setattr(soh, "process_csv", unexpected_processing)
    payload = soh.SOHAdapter().read_dataset(output)
    assert payload["statistics"]["dataset"] == dataset
    assert payload["statistics"]["n_train_pairs"] == result["split_counts"]["train"]

    split_battery_indices = {}
    for role, arrays in payload["split"].items():
        count = result["split_counts"][role]
        assert arrays["x1"].shape == arrays["x2"].shape == (count, 17)
        assert arrays["y1"].shape == arrays["y2"].shape == (count, 1)
        assert arrays["x1"].dtype == arrays["y1"].dtype == np.float32
        assert arrays["cycle_index1"].shape == arrays["cycle_index2"].shape == (count,)
        assert arrays["cycle_index1"].dtype == arrays["cycle_index2"].dtype == np.int64
        assert arrays["battery_index"].shape == (count,)
        assert arrays["battery_index"].dtype == np.int64

        battery_indices = arrays["battery_index"]
        split_battery_indices[role] = set(battery_indices.tolist())
        for battery_idx in split_battery_indices[role]:
            mask = battery_indices == battery_idx
            c1 = arrays["cycle_index1"][mask]
            c2 = arrays["cycle_index2"][mask]
            assert np.all(c2 > c1)
            np.testing.assert_array_equal(c2[:-1], c1[1:])

        tensor_dataset = TensorDataset(
            *(torch.from_numpy(arrays[key]) for key in ("x1", "x2", "y1", "y2"))
        )
        assert len(tensor_dataset) == count

    assert not (split_battery_indices["train"] & split_battery_indices["val"])
    assert not (split_battery_indices["train"] & split_battery_indices["test"])
    assert not (split_battery_indices["val"] & split_battery_indices["test"])

    with pytest.raises(FileExistsError):
        build_dataset_version(cfg, root=tmp_path)

