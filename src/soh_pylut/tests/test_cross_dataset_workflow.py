"""多数据集通用流水线编排与跨数据集汇总端到端测试及动力学指标单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from soh_pylut.evaluation.trajectory import (
    compute_battery_dynamics_metrics,
    summarize_trajectory_dynamics,
)
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_yaml
from workflows.cross_dataset.run_dataset import run_dataset_pipeline
from workflows.cross_dataset.summarize import run_cross_dataset_summary


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def test_dynamics_metrics_exact_values():
    b0 = compute_battery_dynamics_metrics(
        np.array([0, 1, 2, 3]),
        np.array([1.0, 0.9, 0.8, 0.70]),
        np.array([1.0, 0.85, 0.88, 0.72]),
    )
    assert b0["monotonicity_violation_rate"] == pytest.approx(1.0 / 3.0)
    assert b0["eol_bias"] == pytest.approx(0.02)
    assert b0["abs_eol_bias"] == pytest.approx(0.02)

    b1 = compute_battery_dynamics_metrics(
        np.array([2, 0, 1]),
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


def test_all_dataset_pipeline_configs_compose():
    for ds in ("hust", "xjtu", "mit", "tju"):
        cfg = to_plain_dict(compose_config(
            ROOT / "configs",
            config_name=f"workflow/datasets/{ds}",
        ))
        assert cfg["dataset"] == ds.upper()
        assert "baseline" in cfg["stages"]
        assert "compression" in cfg["stages"]
        assert "postcalibration_grid" in cfg["stages"]
        assert "postcalibration_label_budget" in cfg["stages"]
        assert "postcalibration_eval" in cfg["stages"]
        if ds == "hust":
            assert "postcalibration_battery_budget" in cfg["stages"]
            assert "postcalibration_wrong_physics" in cfg["stages"]
            assert "deployment" in cfg["stages"]

    summary_cfg = to_plain_dict(compose_config(
        ROOT / "configs", config_name="workflow/cross_dataset_summary",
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
    _build_synthetic_soh_dataset(tmp_path / "data/processed/xjtu_battery_v001", seed=101)
    repository = require_repository_root(tmp_path)

    # 缩小 HPO 搜索预算以快速完成全 6 模型 + HPO 闭环测试
    training_overrides = [
        "runtime=cpu",
        "trainer.max_epochs=1",
        "trainer.limit_train_batches=1",
        "trainer.limit_val_batches=1",
        "trainer.limit_test_batches=1",
        "data.dataloader.train.batch_size=16",
        "data.dataloader.val.batch_size=16",
        "data.dataloader.test.batch_size=16",
    ]
    search_path = tmp_path / "configs/experiment/soh_loss_search.yaml"
    search_cfg = read_yaml(search_path)
    trial_overrides = [*training_overrides, "run.seed=42", "execution.post_fit_test=false"]
    for job in search_cfg["experiment"]["jobs"]:
        job["overrides"] = [
            "hpo.n_trials=2",
            "hpo.grid_values=[0.1,1.0]",
            f"hpo.overrides={json.dumps(trial_overrides)}",
        ]
    search_path.write_text(
        "# @package _global_\n" + yaml.safe_dump(search_cfg, sort_keys=False),
        encoding="utf-8",
    )

    pipeline_cfg = to_plain_dict(compose_config(
        tmp_path / "configs",
        config_name="workflow/datasets/xjtu",
    ))
    pipeline_cfg["baseline"]["overrides"] = [
        "train.seeds=[0]",
        f"train.training_overrides={json.dumps(training_overrides)}",
    ]
    pipeline_cfg["compression"]["overrides"] = [
        'compress.overrides=["matrix.grids=[{compression:{retention_percentage:[25.0],resolution:[2],quantization_bit:[null,4,8]}},{compression:{retention_percentage:[100.0],resolution:[null],quantization_bit:[8]}}]"]',
        "evaluation.splits=[val,test]",
        "evaluation.oracle_samples=4",
    ]
    pipeline_cfg["postcalibration_grid"]["overrides"] = [
        'matrix.overrides=["matrix.fixed_overrides=[\\"trainer.max_epochs=1\\",\\"data.dataloader.train.batch_size=16\\",\\"data.dataloader.val.batch_size=16\\"]","matrix.grids=[{task:{method:[data_only,data_physics]},data:{label_fraction:[1.0],train_battery_count:[null]},run:{seed:[0]}},{task:{method:[physics_only]},data:{label_fraction:[0.0],train_battery_count:[null]},run:{seed:[0]}}]"]',
        "evaluation.splits=[val,test]",
        "evaluation.oracle_samples=4",
    ]
    pipeline_cfg["postcalibration_label_budget"]["overrides"] = [
        "selection.tags=[M25_R2_B8]",
        'matrix.overrides=["matrix.fixed_overrides=[\\"trainer.max_epochs=1\\",\\"data.dataloader.train.batch_size=16\\",\\"data.dataloader.val.batch_size=16\\"]","matrix.grids=[{task:{method:[data_only,data_physics]},data:{label_fraction:[0.05,1.0],train_battery_count:[null]},run:{seed:[0]}},{task:{method:[physics_only]},data:{label_fraction:[0.0],train_battery_count:[null]},run:{seed:[0]}}]"]',
        "evaluation.splits=[val,test]",
        "evaluation.oracle_samples=4",
    ]
    pipeline_cfg["postcalibration_eval"]["overrides"] = [
        "evaluation.oracle_samples=4",
    ]

    result = run_dataset_pipeline(pipeline_cfg, context=repository)
    assert result["status"] == "success"
    assert result["dataset"] == "XJTU"
    stages = result["stages"]
    assert stages["baseline"]["status"] == "success"
    assert Path(stages["baseline"]["pikan_seed0_checkpoint"]).is_file()
    # 确认 HPO 和训练均真实消费了 xjtu_battery_v001
    hpo_res = read_yaml(stages["baseline"]["search_result"])
    assert "xjtu_battery_v001" in hpo_res["jobs"][0]["result"]["best_train_config"]["data"]["dataset_root"]

    assert stages["compression"]["compressed_count"] == 4
    test_comp_df = pd.read_csv(stages["compression"]["evaluation"]["test"]["summary_csv"])
    assert "dense_pikan" in set(test_comp_df["tag"])
    assert "quant_B8" in set(test_comp_df["tag"])

    # 2 个量化 LUT (B4/B8) × 3 methods × 1 seed = 6
    assert stages["postcalibration_grid"]["calibrated_count"] == 6
    # M25_R2_B8 × (2 methods × 2 fractions + 1 physics_only) = 5
    assert stages["postcalibration_label_budget"]["calibrated_count"] == 5
    assert stages["postcalibration_eval"]["calibrated_count"] == 11

    # 测试流水线断点续跑
    resumed = run_dataset_pipeline({}, context=repository, resume_dir=Path(result["output_dir"]))
    assert resumed["status"] == "success"
    assert resumed["stages"]["baseline"]["output_dir"] == stages["baseline"]["output_dir"]

    # 测试跨数据集汇总直接从 dataset_run_dir 自动发现全部阶段结果
    sum_cfg = to_plain_dict(compose_config(
        tmp_path / "configs",
        config_name="workflow/cross_dataset_summary",
        overrides=[
            f"datasets.XJTU.dataset_run_dir={Path(result['output_dir']).relative_to(tmp_path)}",
        ],
    ))
    sum_res = run_cross_dataset_summary(sum_cfg, context=repository)
    assert sum_res["status"] == "success"
    assert sum_res["datasets"] == ["XJTU"]
    for key in (
        "cross_dataset_baseline_csv",
        "cross_dataset_compression_csv",
        "cross_dataset_recovery_csv",
        "cross_dataset_physics_advantage_csv",
        "cross_dataset_label_budget_csv",
        "cross_dataset_label_budget_physics_advantage_csv",
    ):
        assert Path(sum_res[key]).is_file()
