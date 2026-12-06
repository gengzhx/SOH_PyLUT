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
from soh_pylut.data.views import read_calibration_view, within_battery_permutation
from soh_pylut.experiments.matrix import expand_matrix_jobs
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.components import build_model
from soh_pylut.runners.compress import run_compress
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.tasks.postcalibration_task import calibration_physics_loss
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

    # 再加入一个仅量化 CompactKAN 条目，验证后校准 LUT 网格会自动过滤掉非 LUT 资产
    quant_only_cfg = to_plain_dict(compose_config(
        tmp_path / "configs",
        config_name="compress",
        overrides=[
            f"source.checkpoint={checkpoint.relative_to(tmp_path)}",
            "compression.retention_percentage=null",
            "compression.resolution=null",
            "compression.quantization_bit=8",
        ],
    ))
    q_res = run_compress(quant_only_cfg, context=repository)
    entries.append({
        "tag": "quant_B8",
        "compression_type": "quant_only",
        "retention": 100.0,
        "resolution": None,
        "bitwidth": 8,
        "run_dir": q_res["run_dir"],
        "asset": q_res["asset"],
    })

    index_path = tmp_path / "runs/compressed_models.yaml"
    write_yaml(index_path, {"models": entries})
    return repository, index_path, entries


def test_formal_postcalibration_matrix_and_workflow_configs():
    grid_cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="matrix/soh_postcalibration_grid"))["matrix"]
    jobs, _ = expand_matrix_jobs(grid_cfg)
    # 3 methods × 3 seeds = 9
    assert len(jobs) == 9

    bat_cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="matrix/soh_postcalibration_battery_budget"))["matrix"]
    bat_jobs, bat_params = expand_matrix_jobs(bat_cfg)
    # 2 methods × 5 counts × 3 seeds = 30
    assert len(bat_jobs) == 30
    assert len({tuple(sorted(p.items())) for p in bat_params}) == 30

    lbl_cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="matrix/soh_postcalibration_label_budget"))["matrix"]
    lbl_jobs, lbl_params = expand_matrix_jobs(lbl_cfg)
    # 2 methods × 6 fractions × 3 seeds (36) + physics_only × 1 × 3 seeds (3) = 39
    assert len(lbl_jobs) == 39
    assert len({tuple(sorted(p.items())) for p in lbl_params}) == 39

    wp_cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="matrix/soh_postcalibration_wrong_physics"))["matrix"]
    wp_jobs, wp_params = expand_matrix_jobs(wp_cfg)
    # 5 物理条件 × 2 电池数 × 3 seeds = 30
    assert len(wp_jobs) == 30
    assert len({tuple(sorted(p.items())) for p in wp_params}) == 30

    for name in (
        "workflow/soh_postcalibration_grid",
        "workflow/soh_postcalibration_battery_budget",
        "workflow/soh_postcalibration_label_budget",
        "workflow/soh_postcalibration_wrong_physics",
        "workflow/soh_postcalibration_eval",
    ):
        wf = to_plain_dict(compose_config(
            ROOT / "configs",
            config_name=name,
            overrides=["compression_index=runs/compressed_models.yaml"],
        ))
        assert "workflow" in wf


def test_postcalibration_workflows_end_to_end(postcal_repo):
    repository, index_path, entries = postcal_repo
    grid_mod = _load_workflow("postcal_grid", "workflows/postcalibration/run_grid.py")
    bat_mod = _load_workflow("postcal_bat", "workflows/postcalibration/run_battery_budget.py")
    lbl_mod = _load_workflow("postcal_lbl", "workflows/postcalibration/run_label_budget.py")
    wp_mod = _load_workflow("postcal_wp", "workflows/postcalibration/run_wrong_physics.py")
    eval_mod = _load_workflow("postcal_eval", "workflows/postcalibration/run_evaluate.py")

    # Step 1: 仅消费 2 个量化 LUT 资产（自动过滤 Bfloat 与 quant_B8），跑 3 种方法 × 1 seed（验证并行 max_workers=2）
    grid_wf_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name="workflow/soh_postcalibration_grid",
        overrides=[
            f"compression_index={index_path.relative_to(repository.root)}",
            "evaluation.oracle_samples=4",
        ],
    ))
    grid_wf_cfg["matrix"]["overrides"] = [
        "matrix.max_workers=2",
        'matrix.fixed_overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16"]',
        'matrix.grids=[{task:{method:[data_only,data_physics]},data:{label_fraction:[1.0],train_battery_count:[null]},run:{seed:[0]}},{task:{method:[physics_only]},data:{label_fraction:[0.0],train_battery_count:[null]},run:{seed:[0]}}]',
    ]
    step1 = grid_mod.run_grid_workflow(grid_wf_cfg, context=repository)
    assert step1["status"] == "success"
    assert step1["calibrated_count"] == 2 * 3 * 1

    step1_dir = Path(step1["output_dir"])
    val_eval = step1["evaluation"]["val"]
    assert val_eval["model_count"] == 1 + 2 + 6  # 1 float + 2 uncalibrated + 6 calibrated
    runs_df = pd.read_csv(val_eval["runs_csv"])
    assert set(runs_df["method"]) == {"float_lut", "none", "data_only", "data_physics", "physics_only"}
    assert runs_df["rmse"].notna().all()
    assert runs_df["deployment_tensor_bytes"].notna().all()
    assert Path(val_eval["comparisons_csv"]).is_file()
    assert Path(val_eval["per_battery_csv"]).is_file()

    # Step 1 续跑：直接复用结果不重训
    step1_resumed = grid_mod.run_grid_workflow({}, context=repository, resume_dir=step1_dir)
    assert step1_resumed["calibrated_count"] == 6

    # Step 2a: 电池块数预算
    bat_wf_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name="workflow/soh_postcalibration_battery_budget",
        overrides=[
            f"compression_index={index_path.relative_to(repository.root)}",
            "selection.tags=[M25_R2_B8]",
            "evaluation.oracle_samples=4",
        ],
    ))
    bat_wf_cfg["matrix"]["overrides"] = [
        'matrix.fixed_overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16"]',
        'matrix.grids=[{task:{method:[data_physics]},data:{label_fraction:[1.0],train_battery_count:[1,null]},run:{seed:[0]}}]',
    ]
    step2_bat = bat_mod.run_battery_budget_workflow(bat_wf_cfg, context=repository)
    assert step2_bat["status"] == "success"
    assert step2_bat["calibrated_count"] == 2

    # Step 2b: 标签比例预算
    lbl_wf_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name="workflow/soh_postcalibration_label_budget",
        overrides=[
            f"compression_index={index_path.relative_to(repository.root)}",
            "selection.tags=[M25_R2_B8]",
            "evaluation.oracle_samples=4",
        ],
    ))
    lbl_wf_cfg["matrix"]["overrides"] = [
        'matrix.fixed_overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16"]',
        'matrix.grids=[{task:{method:[data_only]},data:{label_fraction:[0.05,1.0],train_battery_count:[null]},run:{seed:[0]}},{task:{method:[physics_only]},data:{label_fraction:[0.0],train_battery_count:[null]},run:{seed:[0]}}]',
    ]
    step2_lbl = lbl_mod.run_label_budget_workflow(lbl_wf_cfg, context=repository)
    assert step2_lbl["status"] == "success"
    assert step2_lbl["calibrated_count"] == 3

    # Step 2c: 错误物理负对照（验证 5 种 physics_condition 分组不碰撞且 physics_advantage 正确）
    wp_wf_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name="workflow/soh_postcalibration_wrong_physics",
        overrides=[
            f"compression_index={index_path.relative_to(repository.root)}",
            "selection.tags=[M25_R2_B8]",
            "evaluation.oracle_samples=4",
        ],
    ))
    wp_wf_cfg["matrix"]["overrides"] = [
        'matrix.fixed_overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=16","data.dataloader.val.batch_size=16"]',
        'matrix.grids=[{task:{method:[data_only],physics_scale:[1.0]},data:{label_fraction:[1.0],train_battery_count:[null],shuffle_physics:[false]},run:{seed:[0]}},{task:{method:[data_physics],physics_scale:[1.0,0.7]},data:{label_fraction:[1.0],train_battery_count:[null],shuffle_physics:[false]},run:{seed:[0]}},{task:{method:[data_physics],physics_scale:[1.0]},data:{label_fraction:[1.0],train_battery_count:[null],shuffle_physics:[true]},run:{seed:[0]}}]',
    ]
    step2_wp = wp_mod.run_wrong_physics_workflow(wp_wf_cfg, context=repository)
    assert step2_wp["status"] == "success"
    assert step2_wp["calibrated_count"] == 4
    wp_summary_df = pd.read_csv(step2_wp["evaluation"]["val"]["summary_csv"])
    assert {"data_only", "normal", "scale_0.7", "shuffled"} <= set(wp_summary_df["physics_condition"])
    wp_adv_df = pd.read_csv(step2_wp["evaluation"]["val"]["physics_advantage_csv"])
    assert set(wp_adv_df["physics_condition"]) == {"normal", "scale_0.7", "shuffled"}

    # 验证导出资产可独立加载且 DDMM 保持冻结
    source_model = load_model_asset(entries[2]["asset"])
    cal_model = load_model_asset(pd.read_csv(step2_bat["evaluation"]["val"]["runs_csv"]).iloc[-1]["asset"])
    assert isinstance(cal_model.solution_u, LUTKAN)
    for k, v in source_model.dynamical_F.state_dict().items():
        assert torch.equal(v, cal_model.dynamical_F.state_dict()[k])

    # Step 3: 汇总未校准（含 Float LUT）+ Step 1 + Step 2a/2b/2c，在 val/test 统一评价
    eval_wf_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name="workflow/soh_postcalibration_eval",
        overrides=[
            f"compression_index={index_path.relative_to(repository.root)}",
            "calibrated_indices=["
            f"{Path(step1['calibrated_index']).relative_to(repository.root)},"
            f"{Path(step2_bat['calibrated_index']).relative_to(repository.root)},"
            f"{Path(step2_lbl['calibrated_index']).relative_to(repository.root)},"
            f"{Path(step2_wp['calibrated_index']).relative_to(repository.root)}"
            "]",
            "evaluation.oracle_samples=4",
        ],
    ))
    step3 = eval_mod.run_evaluate_workflow(eval_wf_cfg, context=repository)
    assert step3["status"] == "success"
    assert step3["baseline_count"] == 3  # Bfloat + B4 + B8 (quant_B8 excluded)
    assert step3["calibrated_count"] == 6 + 2 + 3 + 4
    for split in ("val", "test"):
        split_summary = step3["evaluation"][split]
        assert split_summary["model_count"] == 18
        assert Path(split_summary["summary_csv"]).is_file()
        assert Path(split_summary["comparisons_csv"]).is_file()
        assert Path(split_summary["per_battery_csv"]).is_file()


def test_within_battery_permutation_preserves_batteries_and_breaks_order():
    battery_index = np.array([0, 0, 0, 0, 1, 2, 2, 3, 3, 3], dtype=np.int64)
    perm = within_battery_permutation(battery_index, seed=7, role="train")

    assert np.array_equal(battery_index[perm], battery_index)
    for battery in np.unique(battery_index):
        positions = np.flatnonzero(battery_index == battery)
        assert sorted(perm[positions].tolist()) == positions.tolist()
        if len(positions) > 1:
            assert not np.array_equal(perm[positions], positions)

    assert np.array_equal(perm, within_battery_permutation(battery_index, seed=7, role="train"))
    assert not np.array_equal(perm, within_battery_permutation(battery_index, seed=8, role="train"))
    assert not np.array_equal(perm, within_battery_permutation(battery_index, seed=7, role="val"))


def test_calibration_physics_loss_scale_and_shuffle_semantics():
    class QuadraticTimeSolution(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w_h = torch.nn.Parameter(torch.tensor([0.2, 0.3]))
            self.w_t = torch.nn.Parameter(torch.tensor(-0.5))

        def forward(self, x):
            h, t = x[:, :-1], x[:, -1:]
            return (h * self.w_h).sum(dim=-1, keepdim=True) + 0.5 * self.w_t * t.square()

    class FeatureRateDynamics(torch.nn.Module):
        def forward(self, z):
            # 取第 0 维特征作为速率目标，使不同样本速率可精确解析核对。
            return z[:, :1]

    solution = QuadraticTimeSolution()
    dynamics = FeatureRateDynamics()
    x1 = torch.tensor(
        [[0.1, 0.2, 0.1], [0.4, -0.1, 0.5], [-0.3, 0.7, 0.9], [0.9, 0.0, 0.2]],
        dtype=torch.float32,
    )
    x2 = x1 + 0.15
    perm = torch.tensor([1, 0, 3, 2])
    u_t1 = solution.w_t * x1[:, -1:]
    u_t2 = solution.w_t * x2[:, -1:]

    base = calibration_physics_loss(solution, dynamics, {"x1": x1, "x2": x2})
    expected_base = 0.5 * ((u_t1 - x1[:, :1]).square().mean() + (u_t2 - x2[:, :1]).square().mean())
    assert torch.allclose(base, expected_base)

    for scale in (0.7, 1.3):
        scaled = calibration_physics_loss(
            solution, dynamics, {"x1": x1, "x2": x2}, physics_scale=scale,
        )
        expected_scaled = 0.5 * (
            (u_t1 - scale * x1[:, :1]).square().mean()
            + (u_t2 - scale * x2[:, :1]).square().mean()
        )
        assert torch.allclose(scaled, expected_scaled)
        assert not torch.allclose(scaled, base)

    shuffled_batch = {
        "x1": x1,
        "x2": x2,
        "x1_target": x1[perm],
        "x2_target": x2[perm],
    }
    shuffled = calibration_physics_loss(solution, dynamics, shuffled_batch)
    expected_shuffled = 0.5 * (
        (u_t1 - x1[perm, :1]).square().mean()
        + (u_t2 - x2[perm, :1]).square().mean()
    )
    assert torch.allclose(shuffled, expected_shuffled)
    assert not torch.allclose(shuffled, base)

    solution.zero_grad()
    shuffled.backward()
    assert solution.w_t.grad is not None
    assert torch.isfinite(solution.w_t.grad)
    assert solution.w_t.grad.abs().item() > 0.0


def test_postcalibration_negative_controls_run_train_end_to_end(postcal_repo):
    repository, _, entries = postcal_repo
    asset_path = entries[2]["asset"]  # M25_R2_B8
    dataset_root = repository.root / "data/processed/hust_battery_v001"

    # 验证 read_calibration_view 在 train / val 上均生成同电池重排的 x1_target / x2_target
    for role in ("train", "val"):
        normal_pools = read_calibration_view(dataset_root, role, seed=0, shuffle_physics=False)
        shuffled_pools = read_calibration_view(dataset_root, role, seed=0, shuffle_physics=True)
        assert "x1_target" not in normal_pools["physics"]
        assert "x1_target" in shuffled_pools["physics"]
        assert "x2_target" in shuffled_pools["physics"]
        assert not torch.equal(shuffled_pools["physics"]["x1"], shuffled_pools["physics"]["x1_target"])

    def _run_control(extra_overrides: list[str]) -> float:
        cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name="postcalibration/single_lut",
            overrides=[
                f"model.asset_path={asset_path}",
                f"data.dataset_root={dataset_root}",
                "data.train_battery_count=null",
                "data.label_fraction=0.0",
                "task.method=physics_only",
                "trainer.max_epochs=1",
                "data.dataloader.train.batch_size=16",
                "data.dataloader.val.batch_size=16",
                *extra_overrides,
            ],
        ))
        res = run_train(cfg, context=repository)
        assert res["status"] == "success"
        val_physics = float(res["metrics"]["fit"]["val_physics_loss"])
        assert np.isfinite(val_physics)
        return val_physics

    val_normal = _run_control([])
    val_scale_07 = _run_control(["task.physics_scale=0.7"])
    val_scale_13 = _run_control(["task.physics_scale=1.3"])
    val_shuffled = _run_control(["data.shuffle_physics=true"])

    assert val_scale_07 != pytest.approx(val_normal)
    assert val_scale_13 != pytest.approx(val_normal)
    assert val_shuffled != pytest.approx(val_normal)
