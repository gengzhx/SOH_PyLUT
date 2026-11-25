"""后校准三步 Workflow（全量矩阵、数据量/标签比例预算、统一评价）与资产导出端到端测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from soh_pylut.compression.artifacts import export_calibrated_asset, load_model_asset
from soh_pylut.experiments.matrix import expand_matrix_jobs
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.components import build_model
from soh_pylut.runners.compress import run_compress
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import write_yaml


ROOT = Path(__file__).resolve().parents[3]


def _load_workflow(name: str, rel_path: str):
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


@pytest.fixture()
def postcal_repo(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    dataset = tmp_path / "data/processed/hust_battery_v001"
    write_yaml(dataset / "dataset.yaml", {
        "build_config": {"adapter": {"_target_": "soh_pylut.data_build.adapters.soh.SOHAdapter"}},
    })
    write_yaml(dataset / "statistics.yaml", {})

    generator = np.random.default_rng(2026)
    for role, batteries in (("train", 4), ("val", 2), ("test", 2)):
        steps = 8
        t = np.linspace(0.0, 1.0, steps, dtype=np.float32)
        features = generator.uniform(-0.8, 0.8, size=(batteries, steps, 17)).astype(np.float32)
        soh = np.clip(1.0 - 0.15 * t - 0.25 * (t ** 2), 0.5, 1.0).astype(np.float32)
        x1 = features[:, :-1].reshape(-1, 17)
        x2 = features[:, 1:].reshape(-1, 17)
        y1 = np.tile(soh[:-1], batteries).reshape(-1, 1)
        y2 = np.tile(soh[1:], batteries).reshape(-1, 1)
        directory = dataset / role
        directory.mkdir(parents=True)
        np.savez(
            directory / f"{role}.npz",
            x1=x1,
            x2=x2,
            y1=y1,
            y2=y2,
            cycle_index1=np.tile(np.arange(steps - 1), batteries),
            cycle_index2=np.tile(np.arange(1, steps), batteries),
            battery_index=np.repeat(np.arange(batteries), steps - 1),
        )

    cfg = to_plain_dict(compose_config(tmp_path / "configs", config_name="training/soh_pikan"))
    torch.manual_seed(2026)
    model = build_model(cfg["model"])
    checkpoint = tmp_path / "runs/source/checkpoints/best.ckpt"
    checkpoint.parent.mkdir(parents=True)
    write_yaml(checkpoint.parent.parent / "config.yaml", cfg)
    torch.save({"state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}}, checkpoint)

    repository = require_repository_root(tmp_path)
    entries = []
    for bitwidth in (None, 4, 8):
        bit_str = "null" if bitwidth is None else str(bitwidth)
        tag = f"M25_R2_B{'float' if bitwidth is None else bitwidth}"
        comp_cfg = to_plain_dict(compose_config(
            tmp_path / "configs",
            config_name="compress",
            overrides=[
                f"source.checkpoint={checkpoint.relative_to(tmp_path)}",
                "compression.retention_percentage=25.0",
                "compression.resolution=2",
                f"compression.quantization_bit={bit_str}",
            ],
        ))
        res = run_compress(comp_cfg, context=repository)
        entries.append({
            "tag": tag,
            "retention": 25.0,
            "resolution": 2,
            "bitwidth": bitwidth,
            "run_dir": res["run_dir"],
            "asset": res["asset"],
        })

    index_path = tmp_path / "runs/compressed_models.yaml"
    write_yaml(index_path, {"models": entries})
    return repository, index_path, entries


def test_formal_postcalibration_matrix_and_workflow_configs():
    grid_cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="matrix/soh_postcalibration_grid"))["matrix"]
    jobs, _ = expand_matrix_jobs(grid_cfg)
    # 3 methods × 3 seeds = 9
    assert len(jobs) == 9

    budget_cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="matrix/soh_postcalibration_budget"))["matrix"]
    budget_jobs, budget_params = expand_matrix_jobs(budget_cfg)
    # 切片 1: 2 methods × 5 counts × 3 seeds (30) + physics_only × 5 counts × 3 seeds (15)
    # 切片 2: 2 methods × 4 fractions × 3 seeds (24)，与切片 1 重叠的 (null, 1.0) 共 2×3=6 个被去重 → 30+15+24-6 = 63
    assert len(budget_jobs) == 63
    assert len({tuple(sorted(p.items())) for p in budget_params}) == 63

    for name in (
        "workflow/soh_postcalibration_grid",
        "workflow/soh_postcalibration_budget",
        "workflow/soh_postcalibration_eval",
    ):
        wf = to_plain_dict(compose_config(
            ROOT / "configs",
            config_name=name,
            overrides=["compression_index=runs/compressed_models.yaml"],
        ))
        assert "workflow" in wf


def test_three_step_postcalibration_workflows_end_to_end(postcal_repo):
    repository, index_path, entries = postcal_repo
    grid_mod = _load_workflow("postcal_grid", "workflows/postcalibration/run_grid.py")
    budget_mod = _load_workflow("postcal_budget", "workflows/postcalibration/run_budget.py")
    eval_mod = _load_workflow("postcal_eval", "workflows/postcalibration/run_evaluate.py")

    # Step 1: 仅消费 2 个量化资产（B4/B8，自动过滤 Bfloat），跑 3 种方法 × 1 seed
    grid_wf_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name="workflow/soh_postcalibration_grid",
        overrides=[
            f"compression_index={index_path.relative_to(repository.root)}",
            "evaluation.oracle_samples=4",
        ],
    ))
    grid_wf_cfg["matrix"]["overrides"] = [
        'matrix.fixed_overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16"]',
        'matrix.grids=[{task:{method:[data_only,data_physics]},data:{label_fraction:[1.0],train_battery_count:[null]},run:{seed:[0]}},{task:{method:[physics_only]},data:{label_fraction:[0.0],train_battery_count:[null]},run:{seed:[0]}}]',
    ]
    step1 = grid_mod.run_grid_workflow(grid_wf_cfg, context=repository)
    assert step1["status"] == "success"
    assert step1["calibrated_count"] == 2 * 3 * 1

    step1_dir = Path(step1["output_dir"])
    val_eval = step1["evaluation"]["val"]
    assert val_eval["model_count"] == 2 + 6  # 2 uncalibrated + 6 calibrated
    runs_df = pd.read_csv(val_eval["runs_csv"])
    assert set(runs_df["method"]) == {"none", "data_only", "data_physics", "physics_only"}
    assert runs_df["rmse"].notna().all()
    assert runs_df["deployment_tensor_bytes"].notna().all()
    assert Path(val_eval["comparisons_csv"]).is_file()
    assert Path(val_eval["per_battery_csv"]).is_file()

    # Step 1 续跑：直接复用结果不重训
    step1_resumed = grid_mod.run_grid_workflow({}, context=repository, resume_dir=step1_dir)
    assert step1_resumed["calibrated_count"] == 6

    # Step 2: 挑选代表性配置 M25_R2_B8，跑不同电池数与标签比例
    budget_wf_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name="workflow/soh_postcalibration_budget",
        overrides=[
            f"compression_index={index_path.relative_to(repository.root)}",
            "selection.tags=[M25_R2_B8]",
            "evaluation.oracle_samples=4",
        ],
    ))
    budget_wf_cfg["matrix"]["overrides"] = [
        'matrix.fixed_overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16"]',
        'matrix.grids=[{task:{method:[data_physics]},data:{label_fraction:[1.0],train_battery_count:[1,null]},run:{seed:[0]}},{task:{method:[data_physics]},data:{label_fraction:[0.5,1.0],train_battery_count:[null]},run:{seed:[0]}}]',
    ]
    step2 = budget_mod.run_budget_workflow(budget_wf_cfg, context=repository)
    assert step2["status"] == "success"
    # (1, 1.0), (null, 1.0), (null, 0.5) 共 3 组（重叠点自动去重）
    assert step2["calibrated_count"] == 3

    # 验证导出资产可独立加载且 DDMM 保持冻结
    source_model = load_model_asset(entries[2]["asset"])
    cal_model = load_model_asset(pd.read_csv(step2["evaluation"]["val"]["runs_csv"]).iloc[-1]["asset"])
    assert isinstance(cal_model.solution_u, LUTKAN)
    for k, v in source_model.dynamical_F.state_dict().items():
        assert torch.equal(v, cal_model.dynamical_F.state_dict()[k])

    # Step 3: 汇总未校准（含 Float LUT）+ Step 1 + Step 2，在 val/test 统一评价
    eval_wf_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name="workflow/soh_postcalibration_eval",
        overrides=[
            f"compression_index={index_path.relative_to(repository.root)}",
            f"calibrated_indices=[{Path(step1['calibrated_index']).relative_to(repository.root)},{Path(step2['calibrated_index']).relative_to(repository.root)}]",
            "evaluation.oracle_samples=4",
        ],
    ))
    step3 = eval_mod.run_evaluate_workflow(eval_wf_cfg, context=repository)
    assert step3["status"] == "success"
    assert step3["baseline_count"] == 3  # Bfloat + B4 + B8
    assert step3["calibrated_count"] == 9  # 6 + 3
    for split in ("val", "test"):
        split_summary = step3["evaluation"][split]
        assert split_summary["model_count"] == 12
        assert Path(split_summary["summary_csv"]).is_file()
        assert Path(split_summary["comparisons_csv"]).is_file()
        assert Path(split_summary["per_battery_csv"]).is_file()
