"""多数据集后校准鲁棒性验证 Workflow 端到端测试及新增动力学指标单元测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from soh_pylut.evaluation.trajectory import (
    compute_battery_dynamics_metrics,
    summarize_trajectory_dynamics,
)
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import write_yaml


ROOT = Path(__file__).resolve().parents[3]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_dynamics_metrics_exact_values():
    # Battery 0: 4 points, 1 upward step out of 3 transitions -> mono = 1/3, eol_bias = 0.72 - 0.70 = +0.02
    b0 = compute_battery_dynamics_metrics(
        np.array([0, 1, 2, 3]),
        np.array([1.0, 0.9, 0.8, 0.70]),
        np.array([1.0, 0.85, 0.88, 0.72]),
    )
    assert b0["monotonicity_violation_rate"] == pytest.approx(1.0 / 3.0)
    assert b0["eol_bias"] == pytest.approx(0.02)
    assert b0["abs_eol_bias"] == pytest.approx(0.02)

    # Battery 1: strictly decreasing -> mono = 0.0, eol_bias = 0.66 - 0.70 = -0.04
    b1 = compute_battery_dynamics_metrics(
        np.array([2, 0, 1]),  # intentionally unsorted to verify cycle sorting
        np.array([0.70, 1.0, 0.85]),
        np.array([0.66, 0.99, 0.84]),
    )
    assert b1["monotonicity_violation_rate"] == pytest.approx(0.0)
    assert b1["eol_bias"] == pytest.approx(-0.04)
    assert b1["abs_eol_bias"] == pytest.approx(0.04)

    summary = summarize_trajectory_dynamics([
        {"knee_error_percent": 2.0, "knee_status": "ok", **b0},
        {"knee_error_percent": 4.0, "knee_status": "ok", **b1},
    ])
    assert summary["monotonicity_violation_rate"] == pytest.approx((1.0 / 3.0 + 0.0) / 2.0)
    assert summary["eol_bias_mean"] == pytest.approx((0.02 - 0.04) / 2.0)
    assert summary["mean_absolute_eol_bias"] == pytest.approx((0.02 + 0.04) / 2.0)


def test_all_cross_dataset_workflow_configs_compose():
    for ds in ("xjtu", "mit", "tju"):
        for stage, extra in (
            ("train", []),
            ("compress", []),
            ("postcalibrate", ["compression_index=runs/compressed_models.yaml"]),
            ("budget", ["compression_index=runs/compressed_models.yaml"]),
        ):
            cfg = to_plain_dict(compose_config(
                ROOT / "configs",
                config_name=f"workflow/cross_dataset/{stage}_{ds}",
                overrides=extra,
            ))
            assert "workflow" in cfg
            assert cfg["dataset"] == ds.upper()

    summary_cfg = to_plain_dict(compose_config(
        ROOT / "configs", config_name="workflow/cross_dataset/summary",
    ))
    assert set(summary_cfg["datasets"].keys()) == {"HUST", "XJTU", "MIT", "TJU"}


def _build_synthetic_soh_dataset(dataset_dir: Path, seed: int) -> None:
    write_yaml(dataset_dir / "dataset.yaml", {
        "build_config": {"adapter": {"_target_": "soh_pylut.data_build.adapters.soh.SOHAdapter"}},
    })
    write_yaml(dataset_dir / "statistics.yaml", {})
    generator = np.random.default_rng(seed)
    for role, batteries in (("train", 4), ("val", 2), ("test", 2)):
        steps = 8
        t = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        features = generator.uniform(-0.8, 0.8, size=(batteries, steps, 17)).astype(np.float32)
        soh = np.clip(1.0 - 0.15 * t - 0.25 * (t ** 2), 0.5, 1.0).astype(np.float32)
        directory = dataset_dir / role
        directory.mkdir(parents=True)
        np.savez(
            directory / f"{role}.npz",
            x1=features[:, :-1].reshape(-1, 17),
            x2=features[:, 1:].reshape(-1, 17),
            y1=np.tile(soh[:-1], batteries).reshape(-1, 1),
            y2=np.tile(soh[1:], batteries).reshape(-1, 1),
            cycle_index1=np.tile(np.arange(steps - 1), batteries),
            cycle_index2=np.tile(np.arange(1, steps), batteries),
            battery_index=np.repeat(np.arange(batteries), steps - 1),
        )


def test_cross_dataset_pipeline_end_to_end(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    _build_synthetic_soh_dataset(tmp_path / "data/processed/xjtu_battery_v002", seed=101)
    repository = require_repository_root(tmp_path)

    train_mod = _load_module("cd_train", "workflows/cross_dataset/01_train/train_dataset.py")
    comp_mod = _load_module("cd_compress", "workflows/cross_dataset/02_compress/compress_dataset.py")
    post_mod = _load_module("cd_postcal", "workflows/cross_dataset/03_postcalibrate/postcalibrate_dataset.py")
    budget_mod = _load_module("cd_budget", "workflows/cross_dataset/04_budget/budget_dataset.py")
    summary_mod = _load_module("cd_summary", "workflows/cross_dataset/04_budget/run_cross_dataset_summary.py")

    # Stage 2: Train XJTU PIKAN (CPU 1 epoch) + resume
    train_cfg = to_plain_dict(compose_config(
        tmp_path / "configs",
        config_name="workflow/cross_dataset/train_xjtu",
        overrides=[
            'train.overrides=["runtime=cpu","trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16","data.dataloader.test.batch_size=16"]',
        ],
    ))
    train_res = train_mod.run_train_dataset(train_cfg, context=repository)
    assert train_res["status"] == "success"
    assert Path(train_res["best_checkpoint"]).is_file()
    for split in ("val", "test"):
        metrics = train_res["evaluation"][split]["metrics"]
        assert metrics["monotonicity_violation_rate"] is not None
        assert metrics["eol_bias_mean"] is not None
        assert metrics["mean_absolute_eol_bias"] is not None
    train_resumed = train_mod.run_train_dataset({}, context=repository, resume_dir=Path(train_res["output_dir"]))
    assert train_resumed["best_checkpoint"] == train_res["best_checkpoint"]

    # Stage 3: Compress XJTU + evaluate before/after compression
    comp_cfg = to_plain_dict(compose_config(
        tmp_path / "configs",
        config_name="workflow/cross_dataset/compress_xjtu",
        overrides=[
            f"compress.trained_model_index={Path(train_res['trained_model_index']).relative_to(tmp_path)}",
            'compress.overrides=["matrix.grids.compression.retention_percentage=[25.0]","matrix.grids.compression.resolution=[2]","matrix.grids.compression.quantization_bit=[null,4,8]"]',
            "evaluation.oracle_samples=4",
        ],
    ))
    comp_res = comp_mod.run_compress_dataset(comp_cfg, context=repository)
    assert comp_res["status"] == "success"
    assert comp_res["compressed_count"] == 3
    test_comp_df = pd.read_csv(comp_res["evaluation"]["test"]["summary_csv"])
    assert "dense_pikan" in set(test_comp_df["tag"])
    assert len(test_comp_df) == 4  # dense + Bfloat + B4 + B8
    assert test_comp_df["eol_bias_mean"].notna().all()
    assert test_comp_df["mean_absolute_eol_bias"].notna().all()
    assert Path(comp_res["evaluation"]["test"]["degradation_csv"]).is_file()

    # Stage 4: Post-calibrate XJTU + physics advantage table
    post_cfg = to_plain_dict(compose_config(
        tmp_path / "configs",
        config_name="workflow/cross_dataset/postcalibrate_xjtu",
        overrides=[
            f"compression_index={Path(comp_res['compression_index']).relative_to(tmp_path)}",
            "evaluation.oracle_samples=4",
        ],
    ))
    post_cfg["matrix"]["overrides"] = [
        'matrix.fixed_overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16"]',
        'matrix.grids=[{task:{method:[data_only,data_physics]},data:{label_fraction:[1.0],train_battery_count:[null]},run:{seed:[0]}},{task:{method:[physics_only]},data:{label_fraction:[0.0],train_battery_count:[null]},run:{seed:[0]}}]',
    ]
    post_res = post_mod.run_postcalibrate_dataset(post_cfg, context=repository)
    assert post_res["status"] == "success"
    assert post_res["calibrated_count"] == 2 * 3 * 1
    test_post = post_res["evaluation"]["test"]
    adv_df = pd.read_csv(test_post["physics_advantage_csv"])
    assert set(adv_df["method"]) == {"data_physics", "physics_only"}
    assert "rmse_delta" in adv_df.columns
    assert "monotonicity_violation_rate_delta" in adv_df.columns
    assert "eol_bias_mean_delta" in adv_df.columns
    assert "mean_absolute_eol_bias_delta" in adv_df.columns

    # Stage 5a: Budget slice on XJTU
    budget_cfg = to_plain_dict(compose_config(
        tmp_path / "configs",
        config_name="workflow/cross_dataset/budget_xjtu",
        overrides=[
            f"compression_index={Path(comp_res['compression_index']).relative_to(tmp_path)}",
            "selection.tags=[M25_R2_B8]",
            "evaluation.oracle_samples=4",
        ],
    ))
    budget_cfg["matrix"]["overrides"] = [
        'matrix.fixed_overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16"]',
        'matrix.grids=[{task:{method:[data_only,data_physics]},data:{label_fraction:[0.5,1.0],train_battery_count:[1,null]},run:{seed:[0]}},{task:{method:[physics_only]},data:{label_fraction:[0.0],train_battery_count:[1,null]},run:{seed:[0]}}]',
    ]
    budget_res = budget_mod.run_budget_dataset(budget_cfg, context=repository)
    assert budget_res["status"] == "success"
    assert budget_res["calibrated_count"] == 10  # 2 methods × 2 frac × 2 bat + physics_only × 2 bat

    # Stage 5b: Cross-dataset summary
    sum_cfg = to_plain_dict(compose_config(
        tmp_path / "configs",
        config_name="workflow/cross_dataset/summary",
        overrides=[
            f"datasets.XJTU.postcalibrate_dir={Path(post_res['output_dir']).relative_to(tmp_path)}",
            f"datasets.XJTU.budget_dir={Path(budget_res['output_dir']).relative_to(tmp_path)}",
        ],
    ))
    sum_res = summary_mod.run_cross_dataset_summary(sum_cfg, context=repository)
    assert sum_res["status"] == "success"
    assert sum_res["datasets"] == ["XJTU"]
    for key in (
        "cross_dataset_recovery_csv",
        "cross_dataset_physics_advantage_csv",
        "cross_dataset_budget_advantage_csv",
        "cross_dataset_budget_physics_advantage_csv",
    ):
        assert Path(sum_res[key]).is_file()
