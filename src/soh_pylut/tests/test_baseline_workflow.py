"""正式 HUST 配方、49 组网格、多 seed 续跑和独立评价汇总验证。"""

from copy import deepcopy
import importlib.util
from itertools import product
import json
import math
from pathlib import Path
import shutil
from types import SimpleNamespace

from hydra.utils import instantiate
import numpy as np
import optuna
import pandas as pd
import pytest
import torch
import yaml

from soh_pylut.data_build.builder import build_dataset_version
from soh_pylut.data_build.schema import FEATURE_COLUMNS
from soh_pylut.evaluation.evaluator import SOHTrajectoryCollector
from soh_pylut.evaluation.knee import compute_battery_knee_error_percent, detect_knee
from soh_pylut.evaluation.trajectory import (
    REGRESSION_METRICS,
    aggregate_seed_metrics,
    summarize_trajectories_by_battery,
)
from soh_pylut.hpo.search_space import suggest_parameters
from soh_pylut.runners import experiment as experiment_runner
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("baseline_workflow", ROOT / "workflows/baseline/run.py")
WORKFLOW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKFLOW)
MODELS = ("mlp", "cnn", "kan", "transformer", "pinn", "pikan")


def _make_repository(root: Path):
    shutil.copytree(ROOT / "configs", root / "configs")
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "src").mkdir()
    return require_repository_root(root)


def test_prepare_baseline_loads_stage_experiments_and_saves_resumable_snapshot(tmp_path):
    repository = _make_repository(tmp_path)
    search_path = tmp_path / "configs/experiment/soh_loss_search.yaml"
    declared = read_yaml(search_path)
    declared["experiment"]["on_error"] = "continue"
    declared["experiment"]["jobs"].reverse()
    search_path.write_text(
        "# @package _global_\n" + yaml.safe_dump(declared, sort_keys=False),
        encoding="utf-8",
    )
    source = search_path.read_text(encoding="utf-8")
    cfg = to_plain_dict(compose_config(
        tmp_path / "configs", config_name="workflow/soh_baseline",
    ))
    cfg["search"]["overrides"] = ["experiment.name=declared_search"]
    original = deepcopy(cfg)

    output, prepared = WORKFLOW.prepare_baseline(cfg, repository)

    loaded = prepared["search"]["experiment"]
    assert loaded["name"] == "declared_search"
    assert loaded["on_error"] == "continue"
    assert loaded["jobs"] == declared["experiment"]["jobs"]
    assert tuple(job["name"] for job in prepared["train"]["experiment"]["jobs"]) == MODELS
    assert prepared["train"]["workflow_name"] == cfg["workflow"]["name"]
    assert output.parent == tmp_path / cfg["workflow"]["output_dir"] / cfg["workflow"]["name"]
    assert read_yaml(output / "config.yaml") == prepared
    assert WORKFLOW.prepare_baseline({}, repository, output) == (output, prepared)
    assert cfg == original
    assert search_path.read_text(encoding="utf-8") == source


def test_formal_recipes_define_98_search_trials_and_18_final_runs():
    config_dir = ROOT / "configs"
    cfg = to_plain_dict(compose_config(config_dir, config_name="workflow/soh_baseline"))
    search, train = (
        to_plain_dict(compose_config(
            config_dir, config_name=cfg[stage]["config_name"], overrides=cfg[stage]["overrides"],
        ))
        for stage in ("search", "train")
    )
    search_jobs = search["experiment"]["jobs"]
    assert [(job["name"], job["type"], job["config_name"]) for job in search_jobs] == [
        ("pinn", "hpo", "hpo/soh_pinn_loss"),
        ("pikan", "hpo", "hpo/soh_pikan_loss"),
    ]
    seeds = cfg["train"]["seeds"]
    search_trials = 0
    for job in search_jobs:
        hpo = to_plain_dict(compose_config(
            config_dir, config_name=job["config_name"], overrides=job.get("overrides", []),
        ))["hpo"]
        search_trials += hpo["n_trials"]
        training = to_plain_dict(compose_config(
            config_dir,
            config_name=hpo.get("task_config") or hpo["training_config"],
            overrides=hpo["overrides"],
        ))
        assert training["run"]["seed"] == 42
        assert training["run"]["seed"] not in seeds
        assert training["run"]["ckpt_path"] is None
        assert training["execution"]["post_fit_test"] is False
    assert search_trials == 98

    train_jobs = train["experiment"]["jobs"]
    assert tuple(job["name"] for job in train_jobs) == MODELS
    assert all(job["type"] == "train" for job in train_jobs)
    assert seeds == [0, 1, 2]
    assert len(train_jobs) * len(seeds) == 18
    assert cfg["summary"]["split"] == "test"
    for job in train_jobs:
        training = to_plain_dict(compose_config(
            config_dir, config_name=job["config_name"], overrides=job.get("overrides", []),
        ))
        assert training["run"]["ckpt_path"] is None
        assert training["execution"]["post_fit_test"] is False
        assert training["callbacks"]["model_checkpoint"]["monitor"] == "val/y/mse"
        physics = job["name"] in ("pinn", "pikan")
        assert training["callbacks"]["early_stopping"]["patience"] == (21 if physics else 11)
        assert training["task"]["lr_schedule"]["scheduler"]["total_epochs"] == 200
    assert not (ROOT / "configs/trainer/soh_smoke.yaml").exists()
    assert not (ROOT / "configs/experiment/soh_baseline_smoke.yaml").exists()


@pytest.mark.parametrize("model", ("pinn", "pikan"))
def test_grid_sampler_covers_exactly_49_unique_loss_combinations(model):
    cfg = to_plain_dict(compose_config(ROOT / "configs", config_name=f"hpo/soh_{model}_loss"))["hpo"]
    study = optuna.create_study(sampler=instantiate(cfg["sampler"], _convert_="all"))
    observed = []

    def objective(trial):
        params = suggest_parameters(trial, cfg["search_space"])
        observed.append((params["task.alpha"], params["task.beta"]))
        return params["task.alpha"] + params["task.beta"]

    study.optimize(objective, n_trials=cfg["n_trials"])
    assert len(observed) == len(set(observed)) == 49
    assert set(observed) == set(product(cfg["grid_values"], repeat=2))
    assert cfg["objective"] == "selection.best_score"
    assert cfg["direction"] == "minimize"


def test_knee_error_units_missing_penalty_and_short_trajectory():
    cycles = np.arange(120) * 3 + 11
    position = np.linspace(0, 1, 120)
    truth = 1 - 0.04 * position - 0.3 * np.maximum(position - 0.55, 0)
    shifted = 1 - 0.04 * position - 0.3 * np.maximum(position - 0.65, 0)
    assert detect_knee(cycles, truth)["available"]
    assert compute_battery_knee_error_percent(cycles, truth, truth)["knee_error_percent"] == 0
    result = compute_battery_knee_error_percent(cycles, truth, shifted)
    assert result["knee_error_percent"] == pytest.approx(10, abs=2)
    assert compute_battery_knee_error_percent(cycles, truth, np.ones(120)) == {
        "knee_error_percent": 100.0, "knee_status": "pred_missing",
        "true_knee_cycle": result["true_knee_cycle"], "pred_knee_cycle": None,
    }
    missing = compute_battery_knee_error_percent(cycles, np.ones(120), truth)
    assert missing["knee_error_percent"] is None
    assert missing["knee_status"] == "true_missing"
    assert detect_knee(cycles[:10], truth[:10])["available"] is False


def test_collector_deduplicates_across_batches_without_mixing_batteries():
    collector = SOHTrajectoryCollector()
    trainer = SimpleNamespace(sanity_checking=False)
    battery = torch.tensor([0, 0, 0, 1, 1, 1])
    cycle = torch.tensor([0, 2, 4, 0, 2, 4])
    for indices in (slice(0, 2), slice(2, 5), slice(5, 6)):
        c = cycle[indices]
        batch = {
            "x1": c.float().reshape(-1, 1), "x2": (c + 2).float().reshape(-1, 1),
            "y1": c.float().reshape(-1, 1), "y2": (c + 2).float().reshape(-1, 1),
            "battery_index": battery[indices], "cycle_index1": c, "cycle_index2": c + 2,
        }
        collector.on_validation_batch_end(
            trainer, lambda batch: {"y": batch["x1"]}, None, batch, 0,
        )
    result = collector.trajectories()
    np.testing.assert_array_equal(result["battery_index"], [0] * 4 + [1] * 4)
    np.testing.assert_array_equal(result["cycle_index"], [0, 2, 4, 6] * 2)
    np.testing.assert_array_equal(result["in_regression"], [True, True, True, False] * 2)
    np.testing.assert_array_equal(result["y_true"], result["y_pred"])


@pytest.fixture(scope="module")
def baseline_workflow_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("formal_baseline")
    repository = _make_repository(root)
    source = root / "data/interim/HUST_data"
    source.mkdir(parents=True)
    for battery in range(6):
        position = np.linspace(0, 1, 80)
        frame = pd.DataFrame({
            name: index + 1 + position * (index + 1) * 0.1 + battery * 0.03
            for index, name in enumerate(FEATURE_COLUMNS)
        })
        frame["capacity"] = 1.1 * (
            1 - 0.04 * position - 0.3 * np.maximum(position - 0.55, 0) - battery * 0.001
        )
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
    cfg = to_plain_dict(compose_config(root / "configs", config_name="workflow/soh_baseline"))
    cfg["train"]["seeds"] = [0, 1]
    training_overrides = [
        "runtime=cpu", "trainer.max_epochs=1",
        "trainer.limit_train_batches=1", "trainer.limit_val_batches=1",
        "trainer.limit_test_batches=1", "data.dataloader.test.batch_size=32",
    ]
    cfg["train"]["training_overrides"] = training_overrides
    search_path = root / "configs/experiment/soh_loss_search.yaml"
    search = read_yaml(search_path)
    trial_overrides = [*training_overrides, "run.seed=42", "execution.post_fit_test=false"]
    for job in search["experiment"]["jobs"]:
        job["overrides"] = [
            "hpo.n_trials=2",
            "hpo.grid_values=[0.1,1.0]",
            f"hpo.overrides={json.dumps(trial_overrides)}",
        ]
    search_path.write_text(
        "# @package _global_\n" + yaml.safe_dump(search, sort_keys=False),
        encoding="utf-8",
    )

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        result = WORKFLOW.run_baseline(cfg, context=repository)
        yield repository, result, cfg, built["split_counts"]["test"]
    finally:
        torch.set_num_threads(original_threads)


def test_real_workflow_passes_best_params_and_writes_two_evaluation_summaries(baseline_workflow_run):
    _, result, _, test_count = baseline_workflow_run
    assert result["status"] == "success"
    searched = read_yaml(result["search_result"])
    assert searched["name"] == "hust_loss_search"
    assert [(job["name"], job["type"]) for job in searched["jobs"]] == [
        ("pinn", "hpo"), ("pikan", "hpo"),
    ]
    search_dirs = set()
    best_params = {}
    search_models = []
    for job in searched["jobs"]:
        hpo = job["result"]
        assert len(hpo["trials"]) == 2
        assert hpo["best_value"] == min(trial["value"] for trial in hpo["trials"])
        for trial in hpo["trials"]:
            search_dirs.add(trial["run_dir"])
            assert read_yaml(Path(trial["run_dir"]) / "train_result.yaml")["metrics"]["test"] == []
        best_params[job["name"]] = hpo["best_params"]
        search_models.append((hpo["best_train_config"], hpo["best_train_result"]["best_checkpoint"]))

    train_models = []
    train_dirs = set()
    assert list(result["training_results"]) == [0, 1]
    for seed, result_path in result["training_results"].items():
        assert Path(result_path).parent.name == f"seed_{seed}"
        trained = read_yaml(result_path)
        assert trained["counts"]["success"] == len(MODELS)
        assert tuple(job["name"] for job in trained["jobs"]) == MODELS
        for job in trained["jobs"]:
            run = job["result"]
            assert run["run_dir"] not in search_dirs
            assert run["metrics"]["test"] == []
            train_dirs.add(run["run_dir"])
            cfg = read_yaml(job["config_path"])
            assert cfg["run"]["seed"] == seed
            assert cfg["run"]["ckpt_path"] is None
            assert cfg["execution"]["post_fit_test"] is False
            for path, value in best_params.get(job["name"], {}).items():
                assert cfg["task"][path.removeprefix("task.")] == value
            train_models.append((cfg, run["best_checkpoint"]))
    assert len(train_dirs) == 2 * len(MODELS)

    evaluation_dir = Path(result["output_dir"]) / "evaluation"
    trained_index = read_yaml(result["trained_models_index"])
    assert trained_index["dataset"] == "HUST"
    assert Path(trained_index["pikan_seed0_checkpoint"]).is_file()
    assert result["pikan_seed0_checkpoint"] == trained_index["pikan_seed0_checkpoint"]

    for group, models in (("search", search_models), ("train", train_models)):
        summary_path = Path(result["evaluation_summaries"][group])
        assert summary_path == evaluation_dir / group / "summary.yaml"
        summary = read_yaml(summary_path)
        assert list(summary) == list(range(1, len(models) + 1))
        for row, (config, checkpoint) in zip(summary.values(), models, strict=True):
            assert set(row) == {"model", "seed", "config", "path", "metrics", "size"}
            assert row["config"] == config
            assert row["path"] == checkpoint
            assert Path(row["path"]).is_file()
            metrics = row["metrics"]
            for metric in REGRESSION_METRICS:
                assert math.isfinite(metrics[f"test/y/{metric}"])
            assert metrics["test/y/count"] == test_count
            assert 0 <= metrics["knee_error_percent"] <= 100
            assert row["size"]["parameter_count"] > 0
            assert row["size"]["solution_state_bytes"] > 0
            assert row["size"]["checkpoint_bytes"] > 0
        assert (evaluation_dir / group / "summary.csv").is_file()
        assert (evaluation_dir / group / "grouped_summary.csv").is_file()
        assert (evaluation_dir / group / "per_battery_metrics.csv").is_file()

    train_csv = pd.read_csv(result["evaluation_csvs"]["train"])
    assert len(train_csv) == 2 * len(MODELS)
    grouped_csv = pd.read_csv(result["evaluation_csvs"]["train_grouped"])
    assert set(grouped_csv["model"]) == set(MODELS)


def test_workflow_failure_stops_before_evaluation(baseline_workflow_run, monkeypatch):
    repository, _, cfg, _ = baseline_workflow_run
    cfg = deepcopy(cfg)
    cfg["workflow"]["name"] = "failed_validation"

    def failure(*args, **kwargs):
        raise RuntimeError("保留训练异常")

    monkeypatch.setattr(experiment_runner, "_run_job", failure)
    with pytest.raises(RuntimeError, match="保留训练异常"):
        WORKFLOW.run_baseline(cfg, context=repository)
    run_dir = next((repository.root / "runs/baseline/failed_validation").glob("*"))
    assert (run_dir / "config.yaml").is_file()
    assert not (run_dir / "experiments/final").exists()
    assert not (run_dir / "evaluation").exists()


def test_resume_retries_only_failed_job_and_rebuilds_summaries(baseline_workflow_run, monkeypatch):
    repository, result, _, _ = baseline_workflow_run
    output_dir = Path(result["output_dir"])
    final_result_path = Path(result["training_results"][1])
    final_state = read_yaml(final_result_path)
    failed_job = final_state["jobs"][-1]
    old_checkpoint = failed_job["result"]["best_checkpoint"]
    final_state["status"] = "failed"
    failed_job["status"] = "failed"
    write_yaml(final_result_path, final_state)
    for path in result["evaluation_summaries"].values():
        Path(path).unlink()

    executed_jobs = []
    original_run_job = experiment_runner._run_job

    def tracked_run_job(job, *args, **kwargs):
        executed_jobs.append((job["name"], job["overrides"]))
        return original_run_job(job, *args, **kwargs)

    monkeypatch.setattr(experiment_runner, "_run_job", tracked_run_job)
    resumed = WORKFLOW.run_baseline({}, context=repository, resume_dir=output_dir)
    assert resumed == result
    assert executed_jobs == [(failed_job["name"], failed_job["overrides"])]
    train_summary = read_yaml(resumed["evaluation_summaries"]["train"])
    assert len(train_summary) == 2 * len(MODELS)
    last = train_summary[len(train_summary)]
    assert last["config"]["run"]["seed"] == 1
    assert last["path"] != old_checkpoint
    assert last["path"] == read_yaml(final_result_path)["jobs"][-1]["result"]["best_checkpoint"]
    assert len(read_yaml(resumed["evaluation_summaries"]["search"])) == 2


def test_write_csv_and_generic_trajectory_primitives(tmp_path):
    csv_path = write_csv(tmp_path / "nested" / "empty.csv", [], columns=("a", "b"))
    assert csv_path.read_text(encoding="utf-8").strip() == "a,b"
    with pytest.raises(ValueError):
        write_csv(tmp_path / "fail.csv", [])

    trajectories = {
        "battery_index": np.array([0, 0, 0, 1, 1, 1]),
        "cycle_index": np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
        "y_true": np.array([1.0, 0.9, 0.8, 1.0, 0.95, 0.9]),
        "y_pred": np.array([1.0, 0.9, 0.7, 1.0, 0.95, 0.9]),
        "in_regression": np.array([True, True, False, True, True, False]),
    }
    batteries = summarize_trajectories_by_battery(trajectories)
    assert len(batteries) == 2
    assert batteries[0]["count"] == 2.0
    assert batteries[0]["trajectory_count"] == 3
    assert batteries[0]["mae"] == pytest.approx(0.0)

    aggregated = aggregate_seed_metrics([
        {"model": "m1", "seed": 0, "mae": 0.1, "mape": 0.1, "mse": 0.01, "rmse": 0.1, "knee_error_percent": 2.0},
        {"model": "m1", "seed": 1, "mae": 0.3, "mape": 0.3, "mse": 0.09, "rmse": 0.3, "knee_error_percent": None},
    ])
    assert len(aggregated) == 1
    assert aggregated[0]["rmse_mean"] == pytest.approx(0.2)
    assert aggregated[0]["knee_error_percent_n_seeds"] == 1
    assert "claim" not in aggregated[0]
