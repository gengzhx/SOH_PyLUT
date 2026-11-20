"""配置化压缩闭环与通过原 run_train 执行的冻结 DDMM 微调。"""

import importlib.util
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from soh_pylut.compression.artifacts import (
    load_model_asset, replace_solution_config, save_model_asset, state_hash,
)
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.layers.active_edges import all_active_edges
from soh_pylut.runners.components import build_model
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import file_hashe, read_yaml, write_yaml


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("compression_workflow", ROOT / "workflows/compression/run.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture()
def repository(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    dataset = tmp_path / "data/processed/hust_battery_v001"
    write_yaml(dataset / "dataset.yaml", {
        "build_config": {"adapter": {"_target_": "soh_pylut.data_build.adapters.soh.SOHAdapter"}},
    })
    write_yaml(dataset / "statistics.yaml", {})
    generator = np.random.default_rng(947)
    for role, batteries in (("train", 2), ("val", 1), ("test", 1)):
        trajectories = generator.uniform(-0.8, 0.8, size=(batteries, 7, 17)).astype(np.float32)
        x1, x2 = trajectories[:, :-1].reshape(-1, 17), trajectories[:, 1:].reshape(-1, 17)
        directory = dataset / role
        directory.mkdir()
        np.savez(directory / f"{role}.npz",
                 x1=x1, x2=x2,
                 y1=np.full((len(x1), 1), 0.9, dtype=np.float32),
                 y2=np.full((len(x1), 1), 0.89, dtype=np.float32),
                 cycle_index1=np.tile(np.arange(6), batteries),
                 cycle_index2=np.tile(np.arange(1, 7), batteries),
                 battery_index=np.repeat(np.arange(batteries), 6))
    cfg = to_plain_dict(compose_config(tmp_path / "configs", config_name="training/soh_pikan"))
    torch.manual_seed(947)
    model = build_model(cfg["model"])
    checkpoint = tmp_path / "runs/source/checkpoints/best.ckpt"
    checkpoint.parent.mkdir(parents=True)
    torch.save({"state_dict": {
        f"model.{key}": value for key, value in model.state_dict().items()
    }}, checkpoint)
    return require_repository_root(tmp_path), checkpoint, model


def _config(repository):
    context, checkpoint, _ = repository
    cfg = to_plain_dict(compose_config(context.root / "configs", config_name="compression/soh_pikan"))
    cfg["source"]["checkpoint"] = str(checkpoint.relative_to(context.root))
    cfg["compression"]["retention_percentages"] = [25.0, 100.0]
    cfg["compression"]["resolutions"] = [2, 16]
    cfg["evaluation"]["oracle_samples"] = 3
    return cfg


def test_zero_fit_workflow_reads_no_test_arrays_and_preserves_source(repository, monkeypatch):
    context, checkpoint, source = repository
    cfg = _config(repository)
    before = file_hashe(checkpoint)
    loaded_paths = []
    original_load = np.load

    def tracked_load(path, *args, **kwargs):
        loaded_paths.append(str(path))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracked_load)
    result = MODULE.run_compression(cfg, context=context)
    assert result["status"] == "success"
    assert len(result["members"]) == 19  # dense + 2 compact + 2M * 2R * 4 representations
    assert result["counts"] == {
        "dense": 1, "pruned_prefinetune": 2, "float_lut": 4, "quantized_lut": 12,
    }
    assert all(Path(path).name in ("train.npz", "val.npz") for path in loaded_paths)
    assert file_hashe(checkpoint) == before
    output = Path(result["run_dir"])
    assert (output / "summary.csv").is_file()
    assert read_yaml(output / "compression_result.yaml")["status"] == "success"
    assert read_yaml(output / "parents/M25/domains.yaml")["source"] == "train_x_current_only"
    for member in result["members"]:
        model, _ = load_model_asset(member["manifest"])
        assert state_hash(model.dynamical_F) == state_hash(source.dynamical_F)
        assert member["metrics"]["count"] == 6
    second = MODULE.run_compression(cfg, context=context)
    assert second["run_dir"] != result["run_dir"]
    assert (output / "frozen_models.yaml").is_file()


def test_compact_finetune_uses_one_optimizer_freezes_ddmm_and_skips_m100(repository):
    context, _, source = repository
    cfg = _config(repository)
    cfg["compression"]["resolutions"] = [2]
    cfg["compression"]["quantization_bits"] = [4]
    cfg["finetune"]["enabled"] = True
    cfg["finetune"]["overrides"] = [
        "runtime=cpu", "trainer.max_epochs=2",
        "trainer.limit_train_batches=1", "trainer.limit_val_batches=1",
        "data.dataloader.train.batch_size=4", "data.dataloader.val.batch_size=4",
        "runtime.dataloader.num_workers=0",
    ]
    result = MODULE.run_compression(cfg, context=context)
    assert result["status"] == "success"
    assert result["counts"]["pruned_finetuned"] == 1
    output = Path(result["run_dir"])
    training = read_yaml(output / "parents/M25/training_result.yaml")
    assert training["metrics"]["test"] == []
    checkpoint = torch.load(training["last_checkpoint"], weights_only=True, map_location="cpu")
    assert len(checkpoint["optimizer_states"]) == 1
    assert checkpoint["epoch"] == 1
    assert not (output / "parents/M100/training_result.yaml").exists()
    member = next(row for row in result["members"] if row["id"] == "M25_finetuned")
    trained, _ = load_model_asset(member["manifest"])
    assert state_hash(trained.dynamical_F) == state_hash(source.dynamical_F)
    assert all(not parameter.requires_grad for parameter in trained.dynamical_F.parameters())
    initial = next(row for row in result["members"] if row["id"] == "M25_prefinetune")
    original, _ = load_model_asset(initial["manifest"])
    assert state_hash(trained.solution_u) != state_hash(original.solution_u)
    # 原训练恢复使用普通 checkpoint，不依赖另一个训练循环。
    training_cfg = read_yaml(output / "parents/M25/training_config.yaml")
    training_cfg["run"]["ckpt_path"] = str(Path(training["last_checkpoint"]).relative_to(context.root))
    training_cfg["trainer"]["max_epochs"] = 3
    resumed = MODULE.run_train(training_cfg, context=context)
    restored = torch.load(resumed["last_checkpoint"], weights_only=True, map_location="cpu")
    assert restored["epoch"] == 2
    assert len(restored["optimizer_states"]) == 1


def test_missing_checkpoint_propagates_instead_of_using_random_model(repository):
    context, _, _ = repository
    cfg = _config(repository)
    cfg["source"]["checkpoint"] = "runs/missing/checkpoints/best.ckpt"
    with pytest.raises(FileNotFoundError):
        MODULE.run_compression(cfg, context=context)


def test_compression_rejects_resume_before_overwriting_any_source_files(repository):
    context, checkpoint, _ = repository
    cfg = _config(repository)
    cfg["run"]["ckpt_path"] = cfg["source"]["checkpoint"]
    before = file_hashe(checkpoint)
    with pytest.raises(ValueError, match="new run"):
        MODULE.run_compression(cfg, context=context)
    assert file_hashe(checkpoint) == before
    assert not (checkpoint.parent.parent / "config.yaml").exists()


def test_pruned_finetuning_runs_standalone_via_dltrain(repository):
    context, _, source = repository
    pikan_cfg = to_plain_dict(compose_config(context.root / "configs", config_name="training/soh_pikan"))
    widths = [source.solution_u.layers[0].in_features] + [
        layer.out_features for layer in source.solution_u.layers
    ]
    compact = CompactKAN.from_dense(source.solution_u, all_active_edges(widths))
    source.solution_u = compact
    source.dynamical_F.requires_grad_(False)
    asset_cfg = replace_solution_config(pikan_cfg["model"], compact)
    manifest = save_model_asset(context.root / "runs/standalone_asset", source, asset_cfg, kind="pruned_prefinetune")
    training_cfg = to_plain_dict(compose_config(
        context.root / "configs",
        config_name="training/soh_pruned_pikan",
        overrides=[
            f"model.manifest_path={manifest.relative_to(context.root)}",
            "runtime=cpu",
            "trainer.max_epochs=1",
            "trainer.limit_train_batches=1",
            "trainer.limit_val_batches=1",
            "data.dataloader.train.batch_size=4",
            "data.dataloader.val.batch_size=4",
            "runtime.dataloader.num_workers=0",
            "execution.post_fit_test=false",
        ],
    ))
    result = run_train(training_cfg, context=context)
    assert result["status"] == "success"
    assert Path(result["best_checkpoint"]).is_file()


def test_compression_runs_as_experiment_job_via_dlrun(repository):
    context, checkpoint, _ = repository
    exp_cfg = to_plain_dict(compose_config(context.root / "configs", config_name="experiment/soh_compression"))
    exp_cfg["experiment"]["jobs"][0]["overrides"] = [
        f"source.checkpoint={checkpoint.relative_to(context.root)}",
        "compression.retention_percentages=[25.0]",
        "compression.resolutions=[2]",
        "compression.quantization_bits=[4]",
        "evaluation.oracle_samples=2",
    ]
    result = run_experiment(exp_cfg, context=context)
    assert result["status"] == "success"
    job = result["jobs"][0]
    assert job["type"] == "compress"
    assert job["status"] == "success"
    assert job["result"]["member_count"] == 4
