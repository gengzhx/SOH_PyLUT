"""固定标签权限、参考损失、三位宽校准及完整性能/拐点交付。"""

from copy import deepcopy
import csv
from functools import partial
import importlib.util
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from soh_pylut.compression.artifacts import (
    load_model_asset, replace_solution_config, save_model_asset, state_hash,
)
from soh_pylut.compression.domains import trace_domains
from soh_pylut.compression.lut_builder import build_float_lut
from soh_pylut.compression.quantization import quantize_lut
from soh_pylut.data.postcalibration import CalibrationBatches, CalibrationStepSampler
from soh_pylut.data.views import (
    build_physics_anchor_view, label_masks, read_calibration_view, select_training_batteries,
)
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.evaluation.trajectory import compute_regression_metrics
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.layers.active_edges import all_active_edges
from soh_pylut.runners import postcalibrate
from soh_pylut.runners.components import build_model
from soh_pylut.runners.compress import run_compress
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.tasks.losses import physics_pair_loss
from soh_pylut.tasks.postcalibration_task import (
    calibration_anchor_loss, calibration_data_loss, calibration_physics_loss,
)
from soh_pylut.tasks.postcalibration_task import SOHPostCalibrationTask
from soh_pylut.tasks.schedulers import build_postcalibration_lr
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import file_hashe, read_yaml, write_yaml


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def repository(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    dataset = tmp_path / "data/processed/hust_battery_v001"
    write_yaml(dataset / "dataset.yaml", {"schema_version": "soh-dataset-v3"})
    write_yaml(dataset / "statistics.yaml", {})
    rng = np.random.default_rng(42)
    for role, batteries in (("train", 3), ("val", 2), ("test", 2)):
        cycles = np.arange(32)
        t = np.linspace(0, 1, len(cycles))
        x = rng.uniform(-0.6, 0.6, (batteries, len(t), 17)).astype(np.float32)
        x[:, :, -1] = (t * 1.8 - 0.9).astype(np.float32)
        y = (0.99 - 0.08 * t - 0.5 * np.maximum(t - 0.55, 0)).astype(np.float32)
        directory = dataset / role
        directory.mkdir()
        np.savez_compressed(
            directory / f"{role}.npz",
            x1=x[:, :-1].reshape(-1, 17), x2=x[:, 1:].reshape(-1, 17),
            y1=np.tile(y[:-1], batteries)[:, None], y2=np.tile(y[1:], batteries)[:, None],
            cycle_index1=np.tile(cycles[:-1], batteries),
            cycle_index2=np.tile(cycles[1:], batteries),
            battery_index=np.repeat(np.arange(batteries), len(t) - 1),
        )
    cfg = {
        "_target_": "soh_pylut.modeling.physics.PhysicsSOHModel",
        "solution_u": {"_target_": "soh_pylut.modeling.layers.bspline_kan.BSplineKAN", "widths": [17, 3, 1]},
        "dynamical_F": {"_target_": "torch.nn.Linear", "in_features": 34, "out_features": 1},
        "input_key": "x1", "output_key": "y",
        "freeze_dynamics": True,
    }
    torch.manual_seed(947)
    model = build_model(cfg)
    edges = [(0, 0, 0), (0, 0, 16), (0, 1, 1), (0, 1, 16), (1, 0, 0), (1, 0, 1)]
    model.solution_u = CompactKAN.from_dense(model.solution_u, edges)
    cfg = replace_solution_config(cfg, model.solution_u)
    compact = save_model_asset(tmp_path / "runs/source/compact", model, cfg, kind="pruned_prefinetune",
                               provenance={"retention": 25.0})
    train = read_soh_split(dataset, "train", ("x1",))
    domains = trace_domains(model.solution_u, torch.from_numpy(train["x1"]))
    floating = build_float_lut(model.solution_u, domains, 8)
    assets = {"compact": compact}
    for bit in (None, 4, 8, 16):
        solution = floating if bit is None else quantize_lut(floating, bit)
        current = deepcopy(model)
        current.solution_u = solution
        name = "float" if bit is None else f"b{bit}"
        assets[name] = save_model_asset(
            tmp_path / "runs/source" / name, current, replace_solution_config(cfg, solution),
            kind="float_lut" if bit is None else "quantized_lut",
            provenance={"retention": 25.0},
        )
    return require_repository_root(tmp_path), dataset, assets


def training_cfg(repository, kind="b4", method="data_physics", fraction=1.0):
    context, _, assets = repository
    return to_plain_dict(compose_config(
        context.root / "configs",
        config_name="training/soh_pruned_pikan" if kind == "compact" else "training/soh_lut_postcalibration",
        overrides=[
            f"model.manifest_path={assets[kind].relative_to(context.root)}",
            f"task.method={method}", f"data.label_fraction={fraction}",
            "runtime=cpu", "trainer.max_epochs=2", "trainer.limit_train_batches=2",
            "trainer.limit_val_batches=1.0", "runtime.dataloader.num_workers=0",
            "data.dataloader.train.batch_size=16", "data.dataloader.val.batch_size=13",
        ] + (
            ["task.beta=0", "task.profile=recovery", "task.monitor=val_objective"]
            if method in ("physics_only", "physics_anchor") else []
        ),
    ))


def stage_cfg(repository, kinds=("b4",)):
    context, _, assets = repository
    cfg = to_plain_dict(compose_config(context.root / "configs", config_name="workflow/soh_postcalibration"))
    cfg["sources"] = [{"id": kind, "manifest_path": str(assets[kind].relative_to(context.root))} for kind in kinds]
    cfg["calibration"]["label_fractions"] = [0.0, 0.5]
    cfg["training"]["overrides"] = [
        "runtime=cpu", "trainer.max_epochs=1", "trainer.limit_train_batches=1",
        "runtime.dataloader.num_workers=0",
        "data.dataloader.train.batch_size=16", "data.dataloader.val.batch_size=13",
    ]
    cfg["evaluation"]["oracle_samples"] = 3
    return cfg


@pytest.mark.parametrize("unit", ["battery", "cycle"])
def test_label_budgets_are_nested_and_count_unique_endpoints(repository, unit):
    _, dataset, _ = repository
    arrays = read_soh_split(dataset, "train")
    previous = np.zeros(len(arrays["x1"]) * 2, dtype=bool)
    for fraction in (0.0, 0.01, 0.1, 0.5, 1.0):
        first, second, manifest = label_masks(arrays, unit=unit, fraction=fraction, seed=9, role="train")
        masks = np.concatenate((first, second))
        assert np.all(~previous | masks)
        assert np.array_equal(second[:-1][arrays["battery_index"][:-1] == arrays["battery_index"][1:]],
                              first[1:][arrays["battery_index"][:-1] == arrays["battery_index"][1:]])
        assert manifest["unique_cycle_count"] == 96
        assert manifest["unique_label_count"] <= 96
        if fraction == 1:
            assert manifest["unique_label_count"] == 96
            assert int(masks.sum()) == 186  # pair 端点出现次数不是标签预算。
        previous = masks


def test_supervised_view_hides_unauthorized_targets_and_physics_has_no_y(repository):
    _, dataset, _ = repository
    pools, manifest = read_calibration_view(
        dataset, "train", method="data_physics", label_unit="cycle", label_fraction=0.1, view_seed=4,
    )
    assert manifest["unique_label_count"] == 10
    assert "y1" not in pools["physics"] and "y2" not in pools["physics"]
    for end in (1, 2):
        assert torch.count_nonzero(pools["data"][f"y{end}"][~pools["data"][f"mask{end}"]]) == 0


@pytest.mark.parametrize("method", ["physics_only", "physics_anchor"])
def test_zero_label_physics_training_never_indexes_any_label_or_opens_test(repository, monkeypatch, method):
    context, dataset, _ = repository
    with np.load(dataset / "train/train.npz") as archive:
        archive_type = type(archive)
    original = archive_type.__getitem__

    def fenced(archive, key):
        assert key not in ("y1", "y2")
        assert Path(archive.zip.filename).name != "test.npz"
        return original(archive, key)

    monkeypatch.setattr(archive_type, "__getitem__", fenced)
    cfg = training_cfg(repository, method=method, fraction=0.0)
    cfg["data"]["train_battery_indices"] = [2]
    result = run_train(cfg, context=context)
    views = read_yaml(Path(result["run_dir"]) / "data_views/views.yaml")
    assert all(view["source_target_arrays_read"] == 0 for view in views.values())
    assert views["train"]["physics_battery_indices"] == [2]
    assert views["val"]["physics_battery_indices"] == [0, 1]
    assert result["metrics"]["test"] == []
    assert result["selection"]["monitor"] == "val_objective"
    checkpoint = torch.load(result["last_checkpoint"], weights_only=True)
    assert len(checkpoint["optimizer_states"]) == 1
    assert checkpoint["calibration_objective"]["method"] == method
    if method == "physics_anchor":
        assert views["train"]["physical_anchor"]["battery_indices"] == [2]
        assert views["val"]["physical_anchor"]["battery_indices"] == [0, 1]
        assert checkpoint["calibration_objective"]["anchor_soh"] == 1.0


def test_pruning_reference_loss_matches_original_pair_loss(repository):
    _, dataset, assets = repository
    model, _ = load_model_asset(assets["compact"])
    model.eval()
    arrays = read_soh_split(dataset, "train")
    batch = {key: torch.from_numpy(value[:7]) for key, value in arrays.items()}
    batch["mask1"] = batch["mask2"] = torch.ones(7, dtype=torch.bool)
    data, monotonic, _, _ = calibration_data_loss(model.solution_u, batch)
    pde = calibration_physics_loss(model.solution_u, model.dynamical_F, batch)
    loss, parts, _ = physics_pair_loss(
        model.solution_u, model.dynamical_F, batch, alpha=0.001, beta=1.0,
    )
    torch.testing.assert_close(data + 0.001 * pde + monotonic, loss)
    torch.testing.assert_close(data, parts["data"])
    torch.testing.assert_close(pde, parts["pde"])
    torch.testing.assert_close(monotonic, parts["monotonic"])


@pytest.mark.parametrize("bits", [4, 8, 16])
def test_quantized_physics_gradient_reaches_only_q_latent(repository, bits):
    _, dataset, assets = repository
    model, _ = load_model_asset(assets[f"b{bits}"])
    arrays = read_soh_split(dataset, "train", ("x1", "x2"))
    batch = {key: torch.from_numpy(value[:8]) for key, value in arrays.items()}
    before = state_hash(model.dynamical_F)
    loss = calibration_physics_loss(model.solution_u, model.dynamical_F, batch)
    loss.backward()
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad)
               for parameter in model.solution_u.parameters())
    assert all(parameter.grad is None for parameter in model.dynamical_F.parameters())
    assert state_hash(model.dynamical_F) == before


def test_data_only_does_not_call_physics_and_cycles_use_global_validation_denominators(repository, monkeypatch):
    from soh_pylut.tasks import postcalibration_task

    def forbidden(*args, **kwargs):
        raise AssertionError("Data-only must not compute physics")

    monkeypatch.setattr(postcalibration_task, "calibration_physics_loss", forbidden)
    context, dataset, assets = repository
    cfg = training_cfg(repository, method="data_only", fraction=0.1)
    cfg["data"]["label_unit"] = "cycle"
    cfg["data"]["validation_label_fraction"] = 0.1
    cfg["task"]["optimizer"]["lr"] = 0.0
    cfg["task"]["lr_schedule"] = None
    result = run_train(cfg, context=context)
    model, _ = load_model_asset(assets["b4"])
    pools, _ = read_calibration_view(
        dataset, "val", method="data_only", label_unit="cycle", label_fraction=0.1, view_seed=0,
    )
    expected, _, _, _ = calibration_data_loss(model.solution_u, pools["data"])
    assert result["selection"]["best_score"] == pytest.approx(float(expected.detach()), rel=1e-6)


def test_dual_pool_batches_cycle_only_training_and_preserve_reference_tail():
    data = {"x1": torch.arange(5)[:, None]}
    physics = {"x1": torch.arange(10)[:, None]}
    batches = CalibrationBatches({"data": data, "physics": physics}, 4, training=True, seed=0)
    assert len(batches) == 3
    assert all(len(batches[index]["data"]["x1"]) == 4 for index in range(3))
    validation = CalibrationBatches({"data": data, "physics": physics}, 4, training=False, seed=0)
    assert sum(len(validation[i].get("data", {}).get("x1", [])) for i in range(3)) == 5
    reference = CalibrationBatches({"data": physics, "physics": physics}, 4, training=True, seed=0, reference=True)
    assert len(reference[2]["data"]["x1"]) == 2
    assert torch.equal(reference[2]["data"]["x1"], reference[2]["physics"]["x1"])


def test_compact_calibration_is_migrated_freezes_ddmm_and_resumes(repository):
    context, _, assets = repository
    cfg = stage_cfg(repository, ("compact",))
    cfg["calibration"]["methods"] = ["none", "data_physics"]
    cfg["calibration"]["label_fractions"] = [1.0]
    cfg["training"]["overrides"][1] = "trainer.max_epochs=2"
    result = postcalibrate.run_postcalibration(cfg, context=context)
    trained = next(member for member in result["members"] if member["method"] == "data_physics")
    model, manifest = load_model_asset(trained["manifest"])
    original, _ = load_model_asset(assets["compact"])
    assert state_hash(model.dynamical_F) == state_hash(original.dynamical_F)
    assert state_hash(model.solution_u) != state_hash(original.solution_u)
    job = Path(result["run_dir"]) / "jobs" / trained["id"]
    training = read_yaml(job / "training_result.yaml")
    assert training["metrics"]["test"] == []
    assert training["selection"]["monitor"] == "val/y/mse"
    assert manifest["provenance"]["calibration"]["profile"] == "pruning_reference"
    restored = torch.load(training["last_checkpoint"], map_location="cpu", weights_only=True)
    assert restored["epoch"] == 1 and len(restored["optimizer_states"]) == 1
    resumed_cfg = read_yaml(job / "training_config.yaml")
    resumed_cfg["run"]["ckpt_path"] = str(Path(training["last_checkpoint"]).relative_to(context.root))
    resumed_cfg["trainer"]["max_epochs"] = 3
    resumed = run_train(resumed_cfg, context=context)
    restored = torch.load(resumed["last_checkpoint"], map_location="cpu", weights_only=True)
    assert restored["epoch"] == 2 and len(restored["optimizer_states"]) == 1
    resumed_cfg["data"]["label_fraction"] = 0.5
    resumed_cfg["trainer"]["max_epochs"] = 4
    with pytest.raises(ValueError, match="data views differ"):
        run_train(resumed_cfg, context=context)


def test_all_bitwidths_and_methods_deliver_full_metrics_and_paired_comparisons(repository):
    context, _, assets = repository
    cfg = stage_cfg(repository, ("b4", "b8", "b16"))
    before = {key: file_hashe(path) for key, path in assets.items()}
    result = postcalibrate.run_postcalibration(cfg, context=context)
    assert result["status"] == "success"
    assert len(result["members"]) == 12
    for split in ("val", "test"):
        summary = result["evaluation"][split]
        assert len(summary["runs"]) == 12
        assert summary["knee_error_unit"] == "percent_of_observed_cycle_span"
        for row in summary["runs"]:
            assert row["count"] == 62
            assert row["battery_count"] == 2 and row["knee_eligible_count"] == 2
            assert row["knee_error_percent"] is not None
            with Path(row["predictions"]).open() as stream:
                trajectories = list(csv.DictReader(stream))
            assert len(trajectories) == 64  # 两个末端 x2 被补入完整轨迹。
            regression = [value for value in trajectories if value["in_regression"] == "True"]
            actual = compute_regression_metrics(
                np.array([float(value["y_true"]) for value in regression]),
                np.array([float(value["y_pred"]) for value in regression]),
            )
            for metric in ("mae", "mape", "mse", "rmse"):
                assert row[metric] == pytest.approx(actual[metric], rel=1e-7)
        destination = Path(result["run_dir"]) / "evaluation" / split
        with (destination / "comparisons.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 9
        assert (destination / "per_battery_metrics.csv").is_file()
    for member in result["members"]:
        if member["method"] != "none":
            weights = torch.load(Path(member["manifest"]).parent / "weights.pt", weights_only=True)
            dtype = torch.int16 if member["bitwidth"] == 16 else torch.int8
            assert all(tensor.dtype == dtype for key, tensor in weights.items() if key.endswith("q_latent"))
    assert before == {key: file_hashe(path) for key, path in assets.items()}


@pytest.mark.parametrize("method", ["physics_only", "physics_anchor"])
def test_zero_label_stage_opens_targets_only_after_all_assets_are_frozen(repository, monkeypatch, method):
    context, dataset, _ = repository
    cfg = stage_cfg(repository)
    cfg["calibration"]["methods"] = ["none", method]
    cfg["calibration"]["label_fractions"] = [0.0]
    with np.load(dataset / "train/train.npz") as archive:
        archive_type = type(archive)
    original_getitem = archive_type.__getitem__
    frozen = False
    original_evaluate = postcalibrate.evaluate_calibration_assets

    def evaluate(*args, **kwargs):
        nonlocal frozen
        assert len(args[0]["members"]) == 2
        assert (args[2].parent / "frozen_models.yaml").is_file()
        frozen = True
        return original_evaluate(*args, **kwargs)

    def fenced(archive, key):
        if key in ("y1", "y2") or Path(archive.zip.filename).name == "test.npz":
            assert frozen
        return original_getitem(archive, key)

    monkeypatch.setattr(postcalibrate, "evaluate_calibration_assets", evaluate)
    monkeypatch.setattr(archive_type, "__getitem__", fenced)
    result = postcalibrate.run_postcalibration(cfg, context=context)
    assert result["status"] == "success" and frozen


def test_unpruned_compact_skips_training_and_float_training_is_rejected(repository):
    context, _, assets = repository
    model, manifest = load_model_asset(assets["compact"])
    dense_cfg = deepcopy(manifest["model"])
    dense_cfg["solution_u"] = {
        "_target_": "soh_pylut.modeling.layers.bspline_kan.BSplineKAN", "widths": [17, 3, 1],
    }
    dense = build_model(dense_cfg)
    dense.solution_u = CompactKAN.from_dense(dense.solution_u, all_active_edges([17, 3, 1]))
    path = save_model_asset(context.root / "runs/full", dense,
                            replace_solution_config(dense_cfg, dense.solution_u), kind="pruned_prefinetune")
    cfg = stage_cfg(repository)
    cfg["sources"] = [{"id": "full", "manifest_path": str(path.relative_to(context.root))}]
    result = postcalibrate.run_postcalibration(cfg, context=context)
    assert len(result["members"]) == 1
    assert not (Path(result["run_dir"]) / "jobs").exists()
    cfg = stage_cfg(repository, ("float",))
    with pytest.raises(ValueError, match="B4/B8/B16"):
        postcalibrate.run_postcalibration(cfg, context=context)


def test_compact_asset_reconversion_and_cascade_do_not_evaluate_test_before_training_freeze(repository):
    context, _, assets = repository
    cfg = stage_cfg(repository, ("compact",))
    cfg["calibration"]["methods"] = ["none", "data_only"]
    cfg["calibration"]["label_fractions"] = [0.5]
    cfg["cascade"]["enabled"] = True
    cfg["cascade"]["overrides"] = [
        "compression.resolutions=[4]", "compression.quantization_bits=[4]",
    ]
    result = postcalibrate.run_postcalibration(cfg, context=context)
    assert result["status"] == "success"
    assert len(result["members"]) == 6
    assert len({row["id"] for row in result["members"]}) == 6
    descendants = [row for row in result["members"] if row["bitwidth"] == 4]
    assert len(descendants) == 4
    for row in descendants:
        _, manifest = load_model_asset(row["manifest"])
        # 转换与再次校准必须保留完整上游恢复历史，不能将当前零标签冒充全链零标签。
        assert "upstream_provenance" in manifest["provenance"]
    conversion_cfg = to_plain_dict(compose_config(context.root / "configs", config_name="compression/soh_pikan"))
    conversion_cfg["source"].update({
        "manifest_path": str(assets["compact"].relative_to(context.root)),
        "dataset_root": cfg["data"]["dataset_root"],
    })
    conversion_cfg["compression"].update({"stage": "lut", "resolutions": [4], "quantization_bits": [8]})
    conversion_cfg["evaluation"]["enabled"] = False
    converted = run_compress(conversion_cfg, context=context)
    assert converted["counts"] == {"float_lut": 1, "quantized_lut": 1}
    assert converted["evaluation_npz_sha256"] is None
    assert not any(Path(converted["run_dir"]).rglob("training_result.yaml"))


def test_reference_postcalibration_lr_uses_epoch_minus_one_and_restores_state():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.Adam([parameter], lr=0.01)
    scheduler = build_postcalibration_lr(optimizer, total_epochs=200)
    values = []
    for epoch in range(200):
        values.append(optimizer.param_groups[0]["lr"])
        index = max(epoch - 1, 0)
        expected = (
            0.002 + 0.008 * index / 29 if index < 30
            else 0.0002 + 0.0049 * (1 + np.cos(np.pi * (index - 30) / 170))
        )
        assert values[-1] == pytest.approx(expected, abs=1e-15)
        optimizer.step()
        scheduler.step()
        if epoch == 50:
            optimizer_state = deepcopy(optimizer.state_dict())
            scheduler_state = deepcopy(scheduler.state_dict())
    assert values[0] == values[1] == 0.002
    restored_optimizer = torch.optim.Adam([parameter], lr=0.01)
    restored_scheduler = build_postcalibration_lr(restored_optimizer, total_epochs=200)
    restored_optimizer.load_state_dict(optimizer_state)
    restored_scheduler.load_state_dict(scheduler_state)
    assert restored_optimizer.param_groups[0]["lr"] == values[51]
    restored_optimizer.step()
    restored_scheduler.step()
    assert restored_optimizer.param_groups[0]["lr"] == values[52]


def test_worker_epoch_indices_update_persistent_worker_orders():
    from torch.utils.data import DataLoader

    dataset = CalibrationBatches(
        {"data": {"x1": torch.arange(19)[:, None]}}, 4, training=True, seed=7,
    )
    sampler = CalibrationStepSampler(dataset)
    loader = DataLoader(dataset, batch_size=None, sampler=sampler, num_workers=2, persistent_workers=True)
    first = torch.cat([batch["data"]["x1"] for batch in loader])
    sampler.set_epoch(1)
    second = torch.cat([batch["data"]["x1"] for batch in loader])
    assert not torch.equal(first, second)
    assert torch.equal(first[:19].flatten().sort().values, second[:19].flatten().sort().values)


def test_validation_only_entry_does_not_create_stage_runs(repository):
    context, _, _ = repository
    cfg = stage_cfg(repository)
    result = postcalibrate.validate_postcalibration_config(cfg, context)
    assert result["training_jobs_upper_bound"] == 3
    assert not (context.root / "runs/postcalibration").exists()
    cfg["calibration"]["label_fractions"] = [-0.1]
    with pytest.raises(ValueError, match="label_fractions"):
        postcalibrate.validate_postcalibration_config(cfg, context)


def test_frozen_asset_tampering_fails_instead_of_reporting_metrics(repository, monkeypatch):
    context, _, _ = repository
    cfg = stage_cfg(repository)
    cfg["calibration"]["methods"] = ["none"]
    original = postcalibrate.evaluate_calibration_assets

    def tamper(frozen, *args, **kwargs):
        path = Path(frozen["members"][0]["manifest"])
        manifest = read_yaml(path)
        manifest["tampered"] = True
        write_yaml(path, manifest)
        return original(frozen, *args, **kwargs)

    monkeypatch.setattr(postcalibrate, "evaluate_calibration_assets", tamper)
    with pytest.raises(ValueError, match="manifest changed"):
        postcalibrate.run_postcalibration(cfg, context=context)
    result = read_yaml(next((context.root / "runs/postcalibration").rglob("postcalibration_result.yaml")))
    assert result["status"] == "failed"


def test_missing_battery_identity_cannot_silently_skip_knee_evaluation(repository):
    context, dataset, _ = repository
    arrays = read_soh_split(dataset, "val")
    arrays.pop("battery_index")
    np.savez_compressed(dataset / "val/val.npz", **arrays)
    cfg = stage_cfg(repository)
    cfg["calibration"]["methods"] = ["none"]
    with pytest.raises(ValueError, match="battery_index"):
        postcalibrate.run_postcalibration(cfg, context=context)


def test_checkpoint_resume_rejects_changed_source_asset(repository):
    context, _, assets = repository
    cfg = training_cfg(repository, method="data_only")
    cfg["trainer"]["max_epochs"] = 1
    result = run_train(cfg, context=context)
    source = read_yaml(assets["b4"])
    source["provenance"]["new_lineage"] = True
    write_yaml(assets["b4"], source)
    cfg["run"]["ckpt_path"] = str(Path(result["last_checkpoint"]).relative_to(context.root))
    cfg["trainer"]["max_epochs"] = 2
    with pytest.raises(ValueError, match="source asset differs"):
        run_train(cfg, context=context)


def test_optimizer_step_projects_latents_without_resetting_moments(repository):
    context, _, _ = repository
    cfg = training_cfg(repository, method="data_only")
    cfg["trainer"]["max_epochs"] = 1
    cfg["trainer"]["limit_train_batches"] = 1
    cfg["task"]["optimizer"]["lr"] = 1e8
    cfg["task"]["lr_schedule"] = None
    result = run_train(cfg, context=context)
    checkpoint = torch.load(result["last_checkpoint"], map_location="cpu", weights_only=True)
    for key, value in checkpoint["state_dict"].items():
        if key.endswith("q_latent"):
            assert bool(torch.all((value >= -8) & (value <= 7)))
    moments = checkpoint["optimizer_states"][0]["state"].values()
    assert any(bool(torch.count_nonzero(state["exp_avg"])) for state in moments)
    assert result["metrics"]["fit"]["train/projection_count"] > 0


def test_source_data_digest_prevents_reusing_same_manifest_with_changed_split(repository):
    context, dataset, assets = repository
    source = read_yaml(assets["b4"])
    source["provenance"]["train_npz_sha256"] = file_hashe(dataset / "train/train.npz")
    write_yaml(assets["b4"], source)
    arrays = read_soh_split(dataset, "train")
    arrays["y1"][0] += 0.01
    np.savez_compressed(dataset / "train/train.npz", **arrays)
    cfg = stage_cfg(repository)
    cfg["calibration"]["methods"] = ["none"]
    with pytest.raises(ValueError, match="train data differ"):
        postcalibrate.run_postcalibration(cfg, context=context)


def test_exact_battery_counts_are_nested_and_independent_of_label_budget(repository):
    _, dataset, _ = repository
    indices = read_soh_split(dataset, "train", ("battery_index",))["battery_index"]
    previous = set()
    for count in (1, 2, 3):
        mask, selection = select_training_batteries(indices, count=count, seed=7)
        chosen = set(selection["selected_battery_indices"])
        assert len(chosen) == count
        assert previous.issubset(chosen)
        assert int(mask.sum()) == count * 31
        assert selection["selected_battery_count"] == count
        repeated, _ = select_training_batteries(indices, count=count, seed=7)
        assert np.array_equal(mask, repeated)
        previous = chosen


@pytest.mark.parametrize("settings", [
    {"count": 0}, {"count": 4}, {"count": 1.5},
    {"indices": []}, {"indices": [2, 2]}, {"indices": [99]},
    {"indices": [0.5]}, {"count": 1, "indices": [2]},
])
def test_battery_selection_rejects_invalid_requests_instead_of_clipping(repository, settings):
    _, dataset, _ = repository
    indices = read_soh_split(dataset, "train", ("battery_index",))["battery_index"]
    with pytest.raises(ValueError, match="train_battery"):
        select_training_batteries(indices, **settings)


@pytest.mark.parametrize("unit,expected_labels", [("battery", 32), ("cycle", 4)])
def test_selected_pools_use_only_authorized_battery_and_keep_original_val(repository, unit, expected_labels):
    _, dataset, _ = repository
    options = {
        "method": "data_physics", "label_unit": unit, "label_fraction": 0.1,
        "view_seed": 3, "train_battery_indices": [2],
    }
    pools, manifest = read_calibration_view(dataset, "train", **options)
    assert set(pools) == {"data", "physics"}
    assert torch.unique(pools["data"]["battery_index"]).tolist() == [2]
    assert torch.unique(pools["physics"]["battery_index"]).tolist() == [2]
    assert manifest["unique_cycle_count"] == 32
    assert manifest["unique_label_count"] == expected_labels
    assert manifest["source_pair_count"] == 93
    assert manifest["eligible_pair_count"] == manifest["physics_pair_count"] == 31
    assert manifest["battery_selection"]["selected_battery_indices"] == [2]
    original = read_soh_split(dataset, "train")
    for end in (1, 2):
        authorized = pools["data"][f"mask{end}"]
        cycles = pools["data"][f"cycle_index{end}"][authorized].numpy()
        expected = original[f"y{end}"][original["battery_index"] == 2][cycles - (end - 1)]
        np.testing.assert_array_equal(pools["data"][f"y{end}"][authorized].numpy(), expected)
    # Train 编号 2 不存在于 Val：若错误复用同号筛选，此处将报错或丢失整个 Val。
    validation, view = read_calibration_view(dataset, "val", **{**options, "label_fraction": None})
    assert view["requested_label_fraction"] == 1.0
    assert view["unique_label_count"] == 64
    assert view["battery_selection"]["mode"] == "all"
    assert view["data_battery_indices"] == view["physics_battery_indices"] == [0, 1]
    assert len(validation["data"]["x1"]) == len(validation["physics"]["x1"]) == 62


def test_explicit_all_train_physics_mode_preserves_supervised_subset(repository):
    _, dataset, _ = repository
    options = {
        "method": "data_physics", "label_unit": "cycle", "label_fraction": 0.2,
        "view_seed": 2, "train_battery_count": 1, "battery_selection_seed": 1,
    }
    limited, selected = read_calibration_view(dataset, "train", **options)
    expanded, all_train = read_calibration_view(dataset, "train", **options, physics_scope="all_train")
    for key in limited["data"]:
        torch.testing.assert_close(limited["data"][key], expanded["data"][key])
    assert selected["physics_pair_count"] == 31
    assert all_train["physics_pair_count"] == 93
    assert all_train["physics_battery_indices"] == [0, 1, 2]
    _, first_val = read_calibration_view(dataset, "val", **options)
    _, second_val = read_calibration_view(dataset, "val", **options, physics_scope="all_train")
    assert first_val == second_val


@pytest.mark.parametrize("kind,scope", [("b4", "selected"), ("compact", "selected"), ("compact", "all_train")])
def test_real_training_respects_pool_scope_without_changing_val_test(repository, monkeypatch, kind, scope):
    context, dataset, _ = repository
    hashes = {role: file_hashe(dataset / role / f"{role}.npz") for role in ("train", "val", "test")}
    cfg = training_cfg(repository, kind=kind, fraction=1.0)
    cfg["data"].update({"train_battery_indices": [2], "physics_scope": scope})
    cfg["trainer"].update({"max_epochs": 1, "limit_train_batches": 1.0})
    seen = {"data": set(), "physics": set()}
    original = SOHPostCalibrationTask.training_step

    def checked(task, batch, index):
        for pool in seen:
            seen[pool].update(batch[pool]["battery_index"].tolist())
        assert set(batch["data"]["battery_index"].tolist()) <= {2}
        if scope == "selected":
            assert set(batch["physics"]["battery_index"].tolist()) <= {2}
        return original(task, batch, index)

    monkeypatch.setattr(SOHPostCalibrationTask, "training_step", checked)
    result = run_train(cfg, context=context)
    assert seen["data"] == {2}
    assert seen["physics"] == ({2} if scope == "selected" else {0, 1, 2})
    views = read_yaml(Path(result["run_dir"]) / "data_views/views.yaml")
    assert views["val"]["unique_label_count"] == 64
    assert views["val"]["source_pair_count"] == views["val"]["eligible_pair_count"] == 62
    assert views["train"]["data_battery_indices"] == [2]
    assert hashes == {role: file_hashe(dataset / role / f"{role}.npz") for role in hashes}


def test_few_battery_matrix_records_selection_and_evaluates_full_original_splits(repository):
    context, _, _ = repository
    cfg = stage_cfg(repository)
    cfg["calibration"].update({
        "methods": ["none", "data_physics"], "label_fractions": [1.0],
        "train_battery_counts": [1, 2], "battery_selection_seeds": [0, 1],
    })
    assert postcalibrate.validate_postcalibration_config(cfg, context)["training_jobs_upper_bound"] == 4
    result = postcalibrate.run_postcalibration(cfg, context=context)
    assert len(result["members"]) == 5
    assert len({member["id"] for member in result["members"]}) == 5
    trained = [member for member in result["members"] if member["method"] != "none"]
    assert {(member["train_battery_count"], member["battery_selection_seed"]) for member in trained} == {
        (1, 0), (1, 1), (2, 0), (2, 1),
    }
    for member in trained:
        _, manifest = load_model_asset(member["manifest"])
        calibration = manifest["provenance"]["calibration"]
        train, val = calibration["views"]["train"], calibration["views"]["val"]
        assert train["data_battery_indices"] == train["physics_battery_indices"] == member["train_battery_indices"]
        assert len(member["train_battery_indices"]) == member["train_battery_count"]
        assert calibration["validation_label_fraction"] == 1.0
        assert val["unique_label_count"] == 64
    for split in ("val", "test"):
        summary = result["evaluation"][split]
        assert len(summary["groups"]) == 5  # 不将不同电池组合混成训练 seed。
        assert {
            (row["train_battery_count"], row["battery_selection_seed"])
            for row in summary["groups"] if row["method"] != "none"
        } == {(1, 0), (1, 1), (2, 0), (2, 1)}
        for row in summary["runs"]:
            assert row["count"] == 62 and row["battery_count"] == 2
            assert row["knee_eligible_count"] == 2
            if row["method"] != "none":
                assert row["train_data_battery_count"] == row["train_physics_battery_count"] == row["train_battery_count"]


def test_explicit_indices_do_not_expand_duplicate_selection_seeds_and_named_recipe_composes(repository):
    context, _, _ = repository
    cfg = stage_cfg(repository)
    cfg["calibration"].update({
        "methods": ["data_physics"], "label_fractions": [1.0],
        "train_battery_indices": [0, 2], "battery_selection_seeds": [0, 1, 2],
    })
    summary = postcalibrate.validate_postcalibration_config(cfg, context)
    assert summary["training_jobs_upper_bound"] == 1
    cfg["calibration"]["train_battery_counts"] = [1]
    with pytest.raises(ValueError, match="not both"):
        postcalibrate.validate_postcalibration_config(cfg, context)
    named = to_plain_dict(compose_config(context.root / "configs", config_name="postcalibration/soh_few_battery"))
    assert named["calibration"]["train_battery_counts"] == [1, 2, 3]
    assert named["calibration"]["physics_scope"] == "selected"


@pytest.mark.parametrize("method,fraction", [("data_physics", 1.0), ("physics_anchor", 0.0)])
@pytest.mark.parametrize("change", [{"train_battery_indices": [0]}, {"physics_scope": "all_train"}])
def test_resume_rejects_changed_training_batteries_or_physics_scope(repository, change, method, fraction):
    context, _, _ = repository
    cfg = training_cfg(repository, method=method, fraction=fraction)
    cfg["data"]["train_battery_indices"] = [2]
    cfg["trainer"]["max_epochs"] = 1
    result = run_train(cfg, context=context)
    cfg["run"]["ckpt_path"] = str(Path(result["last_checkpoint"]).relative_to(context.root))
    cfg["trainer"]["max_epochs"] = 2
    cfg["data"].update(change)
    with pytest.raises(ValueError, match="data views differ"):
        run_train(cfg, context=context)


@pytest.mark.parametrize("method,fraction", [("data_physics", 1.0), ("physics_anchor", 0.0)])
def test_few_battery_cascade_keeps_each_calibrated_parents_selection(repository, method, fraction):
    context, _, _ = repository
    cfg = stage_cfg(repository, ("compact",))
    cfg["calibration"].update({
        "methods": ["none", method], "label_fractions": [fraction],
        "train_battery_counts": [1, 2],
    })
    cfg["cascade"].update({
        "enabled": True,
        "overrides": ["compression.resolutions=[4]", "compression.quantization_bits=[4]"],
    })
    result = postcalibrate.run_postcalibration(cfg, context=context)
    assert len(result["members"]) == 10
    parents = [
        member for member in result["members"]
        if member["bitwidth"] is None and member["method"] != "none"
    ]
    for parent in parents:
        descendants = [
            member for member in result["members"]
            if member["id"].startswith(parent["id"] + "_lut_") and member["method"] != "none"
        ]
        assert len(descendants) == 1
        assert descendants[0]["train_battery_indices"] == parent["train_battery_indices"]
        assert descendants[0]["train_battery_count"] == parent["train_battery_count"]
        if method == "physics_anchor":
            for member in (parent, descendants[0]):
                _, manifest = load_model_asset(member["manifest"])
                views = manifest["provenance"]["calibration"]["views"]
                assert views["train"]["physical_anchor"]["battery_indices"] == parent["train_battery_indices"]
                assert views["val"]["physical_anchor"]["battery_indices"] == [0, 1]
                assert views["train"]["unique_label_count"] == views["val"]["unique_label_count"] == 0


@pytest.mark.parametrize("method,fraction", [("data_physics", 0.1), ("physics_anchor", 0.0)])
def test_prepare_views_entry_uses_same_battery_selection_and_full_val(repository, monkeypatch, method, fraction):
    context, _, _ = repository
    spec = importlib.util.spec_from_file_location("prepare_calibration_views", ROOT / "workflows/postcalibration/prepare_views.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(context.root)
    monkeypatch.setattr("sys.argv", [
        "prepare_views.py", "--output", "runs/prepared",
        "data.train_battery_indices=[2]", "data.label_unit=cycle",
        f"task.method={method}", f"data.label_fraction={fraction}",
    ])
    module.main()
    views = read_yaml(context.root / "runs/prepared/views.yaml")
    assert views["train"]["battery_selection"]["selected_battery_indices"] == [2]
    assert views["train"]["unique_label_count"] == (0 if method == "physics_anchor" else 4)
    assert views["train"]["physics_battery_indices"] == [2]
    assert views["val"]["data_battery_indices"] == ([] if method == "physics_anchor" else [0, 1])
    assert views["val"]["unique_label_count"] == (0 if method == "physics_anchor" else 64)
    if method == "physics_anchor":
        assert views["train"]["physical_anchor"]["battery_indices"] == [2]
        assert views["val"]["physical_anchor"]["battery_indices"] == [0, 1]


def test_anchor_selection_matches_reference_earliest_current_endpoint_and_battery_mean():
    physics = {
        "x1": torch.tensor([[8.0], [7.0], [2.0], [3.0], [6.0], [9.0]]),
        "battery_index": torch.tensor([1, 0, 1, 0, 1, 1]),
        "cycle_index1": torch.tensor([8, 7, 2, 3, 6, 2]),
    }
    anchors, receipt = build_physics_anchor_view(physics)
    assert anchors["x1"].flatten().tolist() == [3.0, 2.0]
    assert receipt["battery_indices"] == [0, 1]
    assert receipt["cycle_indices"] == [3, 2]
    assert receipt["count"] == 2
    # 第一块两行、第二块四行，锚点仍每块一次，而不是按轨迹长度加权。
    solution = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        solution.weight.fill_(2.0)
    loss = calibration_anchor_loss(solution, anchors)
    torch.testing.assert_close(loss, torch.tensor(((6 - 1) ** 2 + (4 - 1) ** 2) / 2))
    loss.backward()
    torch.testing.assert_close(solution.weight.grad, torch.tensor([[21.0]]))


@pytest.mark.parametrize("scope,expected", [("selected", [2]), ("all_train", [0, 1, 2])])
def test_anchor_inputs_follow_physics_scope_and_val_is_independent(repository, scope, expected):
    _, dataset, _ = repository
    options = {
        "method": "physics_anchor", "label_unit": "battery", "label_fraction": 0.0,
        "view_seed": 0, "train_battery_indices": [2], "physics_scope": scope,
    }
    pools, manifest = read_calibration_view(dataset, "train", **options)
    assert set(pools) == {"physics", "anchor"}
    assert manifest["physical_anchor"]["battery_indices"] == expected
    assert manifest["physical_anchor"]["cycle_indices"] == [0] * len(expected)
    assert manifest["physical_anchor"]["count"] == len(expected)
    assert manifest["unique_label_count"] == manifest["source_target_arrays_read"] == 0
    assert all(not key.startswith("y") for pool in pools.values() for key in pool)
    _, val = read_calibration_view(dataset, "val", **{**options, "label_fraction": None})
    assert val["physical_anchor"]["battery_indices"] == [0, 1]
    assert val["source_target_arrays_read"] == 0


def test_anchor_batches_are_fixed_each_training_step_and_once_per_validation(repository):
    _, dataset, _ = repository
    pools, _ = read_calibration_view(
        dataset, "train", method="physics_anchor", label_unit="battery",
        label_fraction=0.0, view_seed=0,
    )
    train = CalibrationBatches(pools, 16, training=True, seed=0)
    assert len(train) == 6  # 锚点不是新的取样池，不改变 PDE 优化步数。
    for epoch in (0, 1):
        train.set_epoch(epoch)
        for index in range(len(train)):
            torch.testing.assert_close(train[index]["anchor"]["x1"], pools["anchor"]["x1"])
    for batch_size in (1, 13, 200):
        validation = CalibrationBatches(pools, batch_size, training=False, seed=0)
        assert sum("anchor" in validation[index] for index in range(len(validation))) == 1
        assert len(validation[0]["anchor"]["x1"]) == 3


@pytest.mark.parametrize("kind", ["compact", "b4", "b8", "b16"])
def test_anchor_objective_and_gradients_match_reference_sum(repository, kind):
    _, dataset, assets = repository
    model, _ = load_model_asset(assets[kind])
    model.eval()
    pools, _ = read_calibration_view(
        dataset, "train", method="physics_anchor", label_unit="battery",
        label_fraction=0.0, view_seed=0,
    )
    batch = CalibrationBatches(pools, 8, training=True, seed=1)[0]
    task = SOHPostCalibrationTask(
        model, method="physics_anchor", optimizer=partial(torch.optim.Adam, lr=0.01),
    )
    total, terms, _ = task._loss(batch)
    expected_anchor = (model.solution_u(pools["anchor"]["x1"]) - 1.0).square().mean()
    expected_physics = calibration_physics_loss(
        model.solution_u, model.dynamical_F, batch["physics"],
    )
    torch.testing.assert_close(total, expected_physics + expected_anchor)
    torch.testing.assert_close(terms["anchor"], expected_anchor)
    total.backward()
    assert any(parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))
               for parameter in model.solution_u.parameters())
    assert all(parameter.grad is None for parameter in model.dynamical_F.parameters())
    # 纯 Physics-only 不能因功能添加而暗中引入锚点。
    pure = SOHPostCalibrationTask(
        model, method="physics_only", optimizer=partial(torch.optim.Adam, lr=0.01),
    )
    pure_loss, pure_terms, _ = pure._loss({"physics": batch["physics"]})
    torch.testing.assert_close(pure_loss, expected_physics)
    assert "anchor" not in pure_terms


@pytest.mark.parametrize("batch_size", [1, 13, 200])
def test_anchor_validation_objective_is_global_physics_plus_battery_mean(repository, batch_size):
    context, dataset, assets = repository
    cfg = training_cfg(repository, method="physics_anchor", fraction=0.0)
    cfg["data"]["dataloader"]["val"]["batch_size"] = batch_size
    cfg["trainer"].update({"max_epochs": 1, "limit_train_batches": 1})
    cfg["task"].update({"anchor_soh": 0.98, "anchor_weight": 0.25, "lr_schedule": None})
    cfg["task"]["optimizer"]["lr"] = 0.0
    result = run_train(cfg, context=context)
    model, _ = load_model_asset(assets["b4"])
    pools, _ = read_calibration_view(
        dataset, "val", method="physics_anchor", label_unit="battery",
        label_fraction=None, view_seed=0,
    )
    pde = calibration_physics_loss(model.solution_u, model.dynamical_F, pools["physics"], create_graph=False)
    anchor = calibration_anchor_loss(model.solution_u, pools["anchor"], target_soh=0.98)
    assert result["selection"]["best_score"] == pytest.approx(float((pde + 0.25 * anchor).detach()), rel=1e-6)
    assert result["metrics"]["fit"]["val_anchor_loss"] == pytest.approx(float(anchor.detach()), rel=1e-6)
    assert "train/anchor_loss" in result["metrics"]["fit"]


def test_anchor_stage_exports_prior_and_full_metrics_without_expanding_default_matrix(repository):
    context, _, _ = repository
    cfg = stage_cfg(repository, ("compact", "b4", "b8", "b16"))
    assert "physics_anchor" not in cfg["calibration"]["methods"]
    cfg["calibration"].update({
        "methods": ["none", "physics_only", "physics_anchor"],
        "label_fractions": [0.0], "train_battery_indices": [2],
    })
    assert postcalibrate.validate_postcalibration_config(cfg, context)["training_jobs_upper_bound"] == 8
    result = postcalibrate.run_postcalibration(cfg, context=context)
    assert len(result["members"]) == 12
    for member in result["members"]:
        if member["method"] == "physics_anchor":
            _, manifest = load_model_asset(member["manifest"])
            prior = manifest["provenance"]["calibration"]["physical_anchor"]
            assert prior["target_soh"] == prior["weight"] == 1.0
            assert prior["target_source"] == "configured_soh_prior_not_measured_labels"
    for split in ("val", "test"):
        for row in result["evaluation"][split]["runs"]:
            assert row["count"] == 62 and row["knee_eligible_count"] == 2
            if row["method"] == "physics_anchor":
                assert row["train_anchor_count"] == 1
                assert row["val_anchor_count"] == 2
                assert row["anchor_soh"] == row["anchor_weight"] == 1.0
                assert row["train_unique_label_count"] == row["val_unique_label_count"] == 0
            else:
                assert row["anchor_soh"] is None and row["train_anchor_count"] == 0
        anchored_groups = [row for row in result["evaluation"][split]["groups"] if row["method"] == "physics_anchor"]
        assert all(row["anchor_soh"] == row["anchor_weight"] == 1.0 for row in anchored_groups)
    named = to_plain_dict(compose_config(context.root / "configs", config_name="postcalibration/soh_physics_anchor"))
    assert named["calibration"]["methods"] == ["none", "physics_only", "physics_anchor"]
    assert named["calibration"]["label_fractions"] == [0.0]


@pytest.mark.parametrize("change", [{"anchor_soh": 0.95}, {"anchor_weight": 0.5}])
def test_anchor_checkpoint_resumes_and_rejects_changed_prior(repository, change):
    context, _, _ = repository
    cfg = training_cfg(repository, method="physics_anchor", fraction=0.0)
    cfg["trainer"]["max_epochs"] = 1
    cfg["data"]["train_battery_indices"] = [2]
    result = run_train(cfg, context=context)
    initial = torch.load(result["last_checkpoint"], map_location="cpu", weights_only=True)
    assert initial["global_step"] == 2
    cfg["run"]["ckpt_path"] = str(Path(result["last_checkpoint"]).relative_to(context.root))
    cfg["trainer"]["max_epochs"] = 2
    resumed = run_train(cfg, context=context)
    state = torch.load(resumed["last_checkpoint"], map_location="cpu", weights_only=True)
    # Lightning 在恢复后的终止保存可能已推进 epoch 游标；用完成计数和更新数核对续训。
    assert state["loops"]["fit_loop"]["epoch_progress"]["total"]["completed"] == 2
    assert state["global_step"] == initial["global_step"] + 2
    assert len(state["optimizer_states"]) == 1
    assert state["lr_schedulers"][0]["last_epoch"] == initial["lr_schedulers"][0]["last_epoch"] + 1
    assert all(moment["step"] == 4 for moment in state["optimizer_states"][0]["state"].values())
    assert state["calibration_views"]["train"]["physical_anchor"]["battery_indices"] == [2]
    assert state["calibration_objective"]["anchor_soh"] == 1.0
    cfg["task"].update(change)
    cfg["trainer"]["max_epochs"] = 3
    with pytest.raises(ValueError, match="objective differs"):
        run_train(cfg, context=context)


def test_anchor_rejects_observed_labels_and_monotonic_supervision(repository):
    _, dataset, assets = repository
    with pytest.raises(ValueError, match="physics_anchor requires label_fraction=0"):
        read_calibration_view(
            dataset, "train", method="physics_anchor", label_unit="battery",
            label_fraction=0.1, view_seed=0,
        )
    model, _ = load_model_asset(assets["b4"])
    with pytest.raises(ValueError, match="monotonic"):
        SOHPostCalibrationTask(
            model, method="physics_anchor", optimizer=partial(torch.optim.Adam, lr=0.01), beta=1.0,
        )
