"""单次压缩与网格压缩工作流闭环。"""

import hashlib
import importlib.util
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch
import yaml

from soh_pylut.compression.artifacts import load_model_asset
from soh_pylut.experiments.matrix import expand_matrix_jobs
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.components import build_model
from soh_pylut.runners.compress import run_compress
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import file_hashe, read_yaml, write_yaml


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("compression_workflow", ROOT / "workflows/compression/run.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _state_hash(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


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
    write_yaml(checkpoint.parent.parent / "config.yaml", cfg)
    torch.save({"state_dict": {
        f"model.{key}": value for key, value in model.state_dict().items()
    }}, checkpoint)
    return require_repository_root(tmp_path), checkpoint, model


def _config(repository):
    context, checkpoint, _ = repository
    cfg = to_plain_dict(compose_config(context.root / "configs", config_name="compress"))
    cfg["source"]["checkpoint"] = str(checkpoint.relative_to(context.root))
    cfg["compression"]["retention_percentage"] = 25.0
    cfg["compression"]["resolution"] = 2
    cfg["compression"]["quantization_bit"] = 4
    return cfg


def test_single_compress_reads_only_train_and_preserves_source(repository, monkeypatch):
    context, checkpoint, source = repository
    cfg = _config(repository)
    before = file_hashe(checkpoint)
    loaded_paths = []
    original_load = np.load

    def tracked_load(path, *args, **kwargs):
        loaded_paths.append(str(path))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracked_load)
    result = run_compress(cfg, context=context)
    assert result["status"] == "success"
    assert [Path(path).name for path in loaded_paths] == ["train.npz"]
    assert file_hashe(checkpoint) == before
    output = Path(result["run_dir"])
    assert (output / "config.yaml").is_file()
    assert read_yaml(output / "compression_result.yaml")["status"] == "success"
    model = load_model_asset(result["asset"])
    assert isinstance(model.solution_u, LUTKAN)
    assert model.solution_u.resolution == 2
    assert model.solution_u.bitwidth == 4
    assert _state_hash(model.dynamical_F) == _state_hash(source.dynamical_F)

    second = run_compress(cfg, context=context)
    assert second["run_dir"] != result["run_dir"]


def test_missing_checkpoint_propagates_instead_of_using_random_model(repository):
    context, _, _ = repository
    cfg = _config(repository)
    cfg["source"]["checkpoint"] = "runs/missing/checkpoints/best.ckpt"
    with pytest.raises(FileNotFoundError):
        run_compress(cfg, context=context)


def test_compression_rejects_resume_before_overwriting_any_source_files(repository):
    context, checkpoint, _ = repository
    cfg = _config(repository)
    cfg["run"]["ckpt_path"] = cfg["source"]["checkpoint"]
    before = file_hashe(checkpoint)
    with pytest.raises(ValueError, match="new run"):
        run_compress(cfg, context=context)
    assert file_hashe(checkpoint) == before


def test_formal_compression_matrix_covers_148_unique_configs():
    matrix_cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="matrix/soh_compression"))["matrix"]
    jobs, params = expand_matrix_jobs(matrix_cfg)
    # 5 仅剪枝 + 3 仅量化 + 35 Float LUT + 105 M×R×B 量化 LUT = 148
    assert len(jobs) == 148
    assert len({tuple(sorted(p.items())) for p in params}) == 148


def test_compression_grid_workflow_runs_and_writes_summary(repository, monkeypatch):
    context, checkpoint, _ = repository
    wf_cfg = to_plain_dict(compose_config(
        context.root / "configs",
        config_name="workflow/soh_compression",
        overrides=[
            f"compress.source_checkpoint={checkpoint.relative_to(context.root)}",
            'compress.overrides=["matrix.grids=[{compression:{retention_percentage:[25.0],resolution:[2],quantization_bit:[null,4]}},{compression:{retention_percentage:[100.0],resolution:[null],quantization_bit:[null,8]}}]"]',
            "evaluation.oracle_samples=2",
            "evaluation.max_pairs=6",
        ],
    ))
    loaded_paths = []
    original_load = np.load

    def tracked_load(path, *args, **kwargs):
        loaded_paths.append(str(path))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracked_load)
    result = MODULE.run_compression_workflow(wf_cfg, context=context)
    assert result["status"] == "success"
    assert result["compressed_count"] == 4
    assert result["model_count"] == 5  # 1 dense_pikan + 4 compressed
    assert all(Path(path).name in ("train.npz", "val.npz") for path in loaded_paths)
    summary_csv = Path(result["summary_csv"])
    summary_yaml = Path(result["summary_yaml"])
    assert summary_csv.is_file()
    assert summary_yaml.is_file()
    rows = yaml.safe_load(summary_yaml.read_text(encoding="utf-8"))
    assert [row["tag"] for row in rows] == [
        "dense_pikan", "M25_R2_Bfloat", "M25_R2_B4", "prune_M100", "quant_B8",
    ]
    assert [row["compression_type"] for row in rows] == [
        "dense", "float_lut", "mrb_quant_lut", "prune_only", "quant_only",
    ]
    assert all(row["count"] == 6.0 for row in rows)
    assert Path(result["evaluation"]["val"]["degradation_csv"]).is_file()

    resumed = MODULE.run_compression_workflow({}, context=context, resume_dir=Path(result["output_dir"]))
    assert resumed["status"] == "success"
    assert resumed["model_count"] == 5


def test_quantization_only_and_pruned_quantization_without_lut(repository, monkeypatch):
    context, checkpoint, source = repository

    # 1. 仅量化（M=null, R=null, B=8）：无需读取 train.npz，保留全部边并量化为 CompactKAN
    cfg_only = _config(repository)
    cfg_only["compression"]["retention_percentage"] = None
    cfg_only["compression"]["resolution"] = None
    cfg_only["compression"]["quantization_bit"] = 8

    loaded_paths = []
    original_load = np.load

    def tracked_load(path, *args, **kwargs):
        loaded_paths.append(str(path))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracked_load)
    res_only = run_compress(cfg_only, context=context)
    assert res_only["status"] == "success"
    assert loaded_paths == []
    quant_only = load_model_asset(res_only["asset"])
    assert isinstance(quant_only.solution_u, CompactKAN)
    assert quant_only.solution_u.bitwidth == 8
    total_dense_edges = sum(
        layer.in_features * layer.out_features for layer in source.solution_u.layers
    )
    assert len(quant_only.solution_u.active_edges) == total_dense_edges
    assert _state_hash(quant_only.dynamical_F) == _state_hash(source.dynamical_F)

    # 2. 剪枝 + 量化（M=25, R=null, B=4）
    cfg_pruned = _config(repository)
    cfg_pruned["compression"]["retention_percentage"] = 25.0
    cfg_pruned["compression"]["resolution"] = None
    cfg_pruned["compression"]["quantization_bit"] = 4
    res_pruned = run_compress(cfg_pruned, context=context)
    assert res_pruned["status"] == "success"
    pruned_quant = load_model_asset(res_pruned["asset"])
    assert isinstance(pruned_quant.solution_u, CompactKAN)
    assert pruned_quant.solution_u.bitwidth == 4
    assert len(pruned_quant.solution_u.active_edges) < total_dense_edges

    # 3. 仅量化资产可直接接入后校准（含 project_codes_ 投影）
    monkeypatch.undo()
    postcal_cfg = to_plain_dict(compose_config(
        context.root / "configs",
        config_name="postcalibration/single_lut",
        overrides=[
            f"model.asset_path={res_only['asset']}",
            f"data.dataset_root={context.root / 'data/processed/hust_battery_v001'}",
            "data.train_battery_count=null",
            "data.label_fraction=1.0",
            "task.method=data_physics",
            "trainer.max_epochs=1",
            "data.dataloader.train.batch_size=8",
            "data.dataloader.val.batch_size=8",
        ],
    ))
    train_res = run_train(postcal_cfg, context=context)
    assert train_res["status"] == "success"


def test_compression_workflow_prune_finetune_from_compact_asset(repository):
    context, checkpoint, _ = repository
    wf_cfg = to_plain_dict(compose_config(
        context.root / "configs",
        config_name="workflow/soh_compression",
        overrides=[
            f"compress.source_checkpoint={checkpoint.relative_to(context.root)}",
            "compress.prune_finetune.enabled=true",
            'compress.prune_finetune.overrides=["trainer.max_epochs=1","data.dataloader.train.batch_size=8","data.dataloader.val.batch_size=8"]',
            'compress.overrides=["matrix.grids=[{compression:{retention_percentage:[25.0,100.0],resolution:[2],quantization_bit:[null,4]}}]"]',
            "evaluation.oracle_samples=2",
            "evaluation.max_pairs=6",
        ],
    ))
    result = MODULE.run_compression_workflow(wf_cfg, context=context)
    assert result["status"] == "success"
    assert result["compressed_count"] == 4
    index_data = yaml.safe_load(Path(result["compression_index"]).read_text(encoding="utf-8"))
    assert "M25" in index_data["finetuned_compact_assets"]
    assert "M100" not in index_data["finetuned_compact_assets"]
    assert Path(index_data["finetuned_compact_assets"]["M25"]).is_file()
    for entry in index_data["models"]:
        loaded = load_model_asset(entry["asset"])
        assert loaded.solution_u is not None

