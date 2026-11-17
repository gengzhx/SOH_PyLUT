"""真实 HUST fixture 构建、六模型共享主干、最佳权重评价与续训。"""

from copy import deepcopy
import csv
import hashlib
import importlib.util
import math
from pathlib import Path
import runpy
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from soh_pylut.data_build.adapters.soh import SOHAdapter
from soh_pylut.data_build.builder import build_dataset_version
from soh_pylut.data_build.schema import FEATURE_COLUMNS
from soh_pylut.evaluation.evaluator import evaluate_checkpoint
from soh_pylut.runners.components import build_model
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml


ROOT = Path(__file__).resolve().parents[3]
SUMMARIZE_SPEC = importlib.util.spec_from_file_location(
    "baseline_summarize", ROOT / "workflows/baseline/summarize.py",
)
SUMMARIZE_MOD = importlib.util.module_from_spec(SUMMARIZE_SPEC)
SUMMARIZE_SPEC.loader.exec_module(SUMMARIZE_MOD)
summarize_baselines = SUMMARIZE_MOD.summarize_baselines
MODELS = ("mlp", "cnn", "kan", "transformer", "pinn", "pikan")


@pytest.fixture(scope="module")
def baseline_run(tmp_path_factory):
    """生成最小 HUST CSV 并走正式 Builder/experiment，不依赖私有数据。"""
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("soh_baseline")
    shutil.copytree(ROOT / "configs", root / "configs")
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "src").mkdir()
    source = root / "data" / "interim" / "HUST_data"
    source.mkdir(parents=True)
    for battery in range(6):
        position = np.arange(12, dtype=np.float64)
        frame = pd.DataFrame({
            name: index + 1 + position * (index + 1) * 0.01 + battery * 0.03
            for index, name in enumerate(FEATURE_COLUMNS)
        })
        frame["capacity"] = 1.1 * (0.99 - 0.005 * position - battery * 0.001)
        frame.to_csv(source / f"battery-{battery}.csv", index=False)
    built = build_dataset_version({
        "name": "hust_fixture", "version": "hust_battery_v001",
        "output_root": "data/processed/hust_battery_v001",
        "overwrite": False, "seed": 42,
        "adapter": {"_target_": "soh_pylut.data_build.adapters.soh.SOHAdapter"},
        "source": {"dataset": "HUST", "root": str(source)},
        "split": {"train": 0.5, "val": 0.25, "test": 0.25},
        "statistics": {},
    }, root=root)
    repository = require_repository_root(root)
    cfg = to_plain_dict(compose_config(
        root / "configs", config_name="experiment/soh_baseline",
    ))
    for job in cfg["experiment"]["jobs"]:
        job["overrides"] = [
            "runtime=cpu",
            "trainer.max_epochs=1",
            "trainer.limit_train_batches=1",
            "trainer.limit_val_batches=1",
            "trainer.limit_test_batches=1",
            "data.dataloader.train.batch_size=4",
            "data.dataloader.val.batch_size=4",
            "data.dataloader.test.batch_size=5",
        ]
    result = run_experiment(cfg, context=repository)
    yield repository, result, built
    torch.set_num_threads(original_threads)


def test_six_models_use_shared_experiment_and_save_real_checkpoints(baseline_run):
    repository, experiment, _ = baseline_run
    assert experiment["status"] == "success"
    assert experiment["counts"]["success"] == 6
    assert tuple(job["name"] for job in experiment["jobs"]) == MODELS
    for job in experiment["jobs"]:
        result = job["result"]
        cfg = read_yaml(Path(job["config_path"]))
        assert result["status"] == "success"
        assert result["metrics"]["test"] == []
        assert result["selection"]["monitor"] == "val/y/mse"
        assert math.isfinite(result["selection"]["best_score"])
        assert Path(result["best_checkpoint"]).is_file()
        assert Path(result["last_checkpoint"]).is_file()
        assert read_yaml(Path(result["run_dir"]) / "train_result.yaml") == result
        checkpoint = torch.load(
            result["last_checkpoint"], map_location="cpu", weights_only=False
        )
        physics = job["name"] in ("pinn", "pikan")
        assert len(checkpoint["optimizer_states"]) == (2 if physics else 1)
        assert len(checkpoint["lr_schedulers"]) == 1
        assert checkpoint["epoch"] == 0
        assert result["metrics"]["fit"]["val/y/count"] == 4
        torch.manual_seed(cfg["run"]["seed"])
        initial = build_model(cfg["model"])
        trained = {
            key.removeprefix("model."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        }
        initial_state = initial.state_dict()
        groups = ("solution_u.", "dynamical_F.") if physics else ("network.",)
        for prefix in groups:
            assert any(
                not torch.equal(value, trained[key])
                for key, value in initial_state.items()
                if key.startswith(prefix) and value.is_floating_point()
            )


@pytest.mark.parametrize("name", MODELS)
def test_best_checkpoint_full_validation_matches_direct_predictions(baseline_run, name):
    repository, experiment, built = baseline_run
    job = next(job for job in experiment["jobs"] if job["name"] == name)
    cfg = read_yaml(Path(job["config_path"]))
    checkpoint_path = Path(job["result"]["best_checkpoint"])
    original = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    evaluated = evaluate_checkpoint(
        cfg, checkpoint_path, full_split=True, context=repository,
    )
    assert evaluated["stage"] == "val"
    assert evaluated["batch_limit"] == 1.0
    assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == original
    arrays = SOHAdapter().read_dataset(
        repository.root / cfg["data"]["dataset_root"]
    )["split"]["val"]
    model = build_model(cfg["model"]).eval()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict({
        key.removeprefix("model."): value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith("model.")
    })
    with torch.no_grad():
        prediction = model({"x1": torch.from_numpy(arrays["x1"])})["y"].double().numpy()
    target = arrays["y1"].astype(np.float64)
    error = prediction - target
    expected = {
        "mae": np.abs(error).mean(),
        "mape": (np.abs(error) / np.abs(target)).mean(),
        "mse": np.square(error).mean(),
        "rmse": np.sqrt(np.square(error).mean()),
        "count": built["split_counts"]["val"],
    }
    for metric, value in expected.items():
        assert evaluated["metrics"][f"val/y/{metric}"] == pytest.approx(
            value, rel=1e-5, abs=1e-7,
        )


def test_fixture_post_fit_test_loads_best_checkpoint(baseline_run):
    repository, experiment, _ = baseline_run
    cfg = read_yaml(Path(experiment["jobs"][-1]["config_path"]))
    cfg["execution"]["post_fit_test"] = True
    result = run_train(cfg, context=repository)
    tested = result["metrics"]["test"][0]
    assert tested["test/y/count"] == 5
    independent = evaluate_checkpoint(
        cfg, result["best_checkpoint"], stage="test", context=repository,
    )
    assert tested == independent["metrics"]


@pytest.mark.parametrize("name", ("mlp", "pinn", "pikan"))
def test_resume_restores_optimizers_scheduler_and_epoch(baseline_run, name):
    repository, experiment, _ = baseline_run
    job = next(job for job in experiment["jobs"] if job["name"] == name)
    cfg = read_yaml(Path(job["config_path"]))
    # 在完整 epoch 边界停止，LR 计划保持三轮；不以 mid-epoch max_steps
    # 停止代替 epoch-boundary 恢复，两者在 Lightning 中不是同一契约。
    cfg["trainer"]["max_epochs"] = 1
    cfg["task"]["lr_schedule"]["scheduler"]["total_epochs"] = 3
    # 确保每轮都更新 last.ckpt，不因单批验证指标波动而跳过末轮保存。
    cfg["callbacks"]["model_checkpoint"]["save_top_k"] = -1
    physics = name in ("pinn", "pikan")
    first = run_train(cfg, context=repository)
    cfg["run"]["ckpt_path"] = str(
        Path(first["last_checkpoint"]).relative_to(repository.root)
    )
    cfg["trainer"]["max_epochs"] = 3
    resumed = run_train(cfg, context=repository)
    assert resumed["run_dir"] == first["run_dir"]
    state = torch.load(
        resumed["last_checkpoint"], map_location="cpu", weights_only=False
    )
    assert state["epoch"] == 2
    assert state["global_step"] == (6 if physics else 3)
    assert len(state["optimizer_states"]) == (2 if physics else 1)
    for optimizer in state["optimizer_states"]:
        assert all(item["step"].item() == 3 for item in optimizer["state"].values())
    assert state["lr_schedulers"][0]["last_epoch"] == 3
    assert state["lr_schedulers"][0]["total_iters"] == 3
    assert state["optimizer_states"][0]["param_groups"][0]["lr"] == pytest.approx(0.01)
    if physics:
        assert state["optimizer_states"][1]["param_groups"][0]["lr"] == 0.001


def test_summary_retains_failure_and_does_not_use_fit_snapshot(baseline_run):
    repository, experiment, _ = baseline_run
    modified = deepcopy(experiment)
    for job in modified["jobs"]:
        job["result"]["metrics"]["fit"]["val/y/mse"] = -999.0
    modified["jobs"].append({
        "name": "failed_member", "status": "failed", "config_path": None,
        "result": None, "error": {"message": "保留真实失败"},
    })
    rows = summarize_baselines(modified, context=repository)
    assert len(rows) == 7
    for row in rows[:6]:
        assert row["mse"] >= 0
        assert row["count"] == 4
        assert row["batch_limit"] == 1
    assert rows[-1]["status"] == "failed"
    assert "mse" not in rows[-1]
    assert rows[-1]["error"]["message"] == "保留真实失败"
    with pytest.raises(FileNotFoundError):
        evaluate_checkpoint(
            read_yaml(Path(experiment["jobs"][0]["config_path"])),
            repository.root / "runs" / "missing" / "checkpoints" / "best.ckpt",
            context=repository,
        )


def test_summary_script_exports_yaml_and_csv_without_overwriting(
    baseline_run, monkeypatch, capsys
):
    repository, experiment, _ = baseline_run
    source = Path(experiment["output_dir"]) / "experiment_result.yaml"
    monkeypatch.chdir(repository.root)
    monkeypatch.setattr(sys, "argv", [
        "summarize.py", str(source.relative_to(repository.root)),
    ])
    runpy.run_path(str(ROOT / "workflows/baseline/summarize.py"), run_name="__main__")
    output = Path(capsys.readouterr().out.strip().splitlines()[-1])
    saved = read_yaml(output / "summary.yaml")
    assert saved["mape_unit"] == "fraction"
    assert saved["stage"] == "val"
    assert saved["full_split"] is False
    with (output / "summary.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert all(float(row["count"]) == 4 for row in rows)
    runpy.run_path(str(ROOT / "workflows/baseline/summarize.py"), run_name="__main__")
    second = Path(capsys.readouterr().out.strip().splitlines()[-1])
    assert second != output
    assert (output / "summary.yaml").is_file()
