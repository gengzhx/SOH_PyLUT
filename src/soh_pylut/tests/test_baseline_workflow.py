"""正式 HUST 配方、49 组网格、冻结边界及同路径缩减端到端验证。"""

from copy import deepcopy
import csv
import importlib.util
from itertools import product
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
from soh_pylut.evaluation.trajectory import aggregate_seed_metrics, summarize_trajectories_by_battery
from soh_pylut.hpo.search_space import suggest_parameters
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_csv


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("baseline_workflow", ROOT / "workflows/baseline/run.py")
WORKFLOW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKFLOW)
REPORT_SPEC = importlib.util.spec_from_file_location("baseline_report", ROOT / "workflows/baseline/report.py")
REPORT = importlib.util.module_from_spec(REPORT_SPEC)
REPORT_SPEC.loader.exec_module(REPORT)
aggregate_baseline_runs = REPORT.aggregate_baseline_runs
export_baseline_comparison = REPORT.export_baseline_comparison


def test_search_jobs_are_declared_as_public_experiment_jobs():
    repository = require_repository_root(ROOT)
    pure_experiment = to_plain_dict(compose_config(ROOT / "configs", config_name="experiment/soh_baseline"))
    assert "baseline" not in pure_experiment
    cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="workflow/soh_baseline"))
    assert cfg["baseline"]["search_config"] == "experiment/soh_loss_search"
    assert "searches" not in cfg["baseline"]
    declared = to_plain_dict(compose_config(
        ROOT / "configs", config_name=cfg["baseline"]["search_config"],
    ))
    assert declared["experiment"]["jobs"] == [
        {"name": "pinn", "type": "hpo", "config_name": "hpo/soh_pinn_loss"},
        {"name": "pikan", "type": "hpo", "config_name": "hpo/soh_pikan_loss"},
    ]
    loaded = WORKFLOW.search_experiment(cfg, repository)
    assert loaded["experiment"]["name"] == declared["experiment"]["name"]
    assert loaded["experiment"]["on_error"] == declared["experiment"]["on_error"]
    for actual, expected in zip(loaded["experiment"]["jobs"], declared["experiment"]["jobs"]):
        assert {key: actual[key] for key in expected} == expected


def test_search_experiment_preserves_declared_order_and_override_precedence(tmp_path):
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    repository = require_repository_root(tmp_path)
    search_path = tmp_path / "configs/experiment/soh_loss_search.yaml"
    declared = read_yaml(search_path)
    declared["experiment"]["name"] = "declared_search"
    declared["experiment"]["on_error"] = "continue"
    declared["experiment"]["jobs"].reverse()
    declared["experiment"]["jobs"][0]["overrides"] = [
        "hpo.n_trials=3",
        'hpo.overrides=["run.seed=7","task.optimizer.dynamics.lr=0.0007","execution.post_fit_test=true"]',
    ]
    search_path.write_text(
        "# @package _global_\n" + yaml.safe_dump(declared, sort_keys=False),
        encoding="utf-8",
    )
    source = search_path.read_text(encoding="utf-8")
    cfg = to_plain_dict(compose_config(
        tmp_path / "configs", config_name="workflow/soh_baseline",
    ))
    cfg["baseline"]["search_seed"] = 19
    cfg["baseline"]["hpo_overrides"] = ["hpo.n_trials=2"]
    cfg["baseline"]["training_overrides"] = ["runtime=cpu", "trainer.max_epochs=3"]
    original = deepcopy(cfg)

    loaded = WORKFLOW.search_experiment(cfg, repository)["experiment"]

    assert loaded["name"] == "declared_search"
    assert loaded["on_error"] == "continue"
    assert [job["name"] for job in loaded["jobs"]] == ["pikan", "pinn"]
    job = loaded["jobs"][0]
    assert job["type"] == "hpo"
    assert job["config_name"] == "hpo/soh_pikan_loss"
    hpo = to_plain_dict(compose_config(
        tmp_path / "configs", config_name=job["config_name"], overrides=job["overrides"],
    ))["hpo"]
    assert hpo["n_trials"] == 2
    training = to_plain_dict(compose_config(
        tmp_path / "configs", config_name=hpo["training_config"], overrides=hpo["overrides"],
    ))
    assert training["task"]["optimizer"]["dynamics"]["lr"] == 0.0007
    assert training["trainer"]["max_epochs"] == 3
    assert training["runtime"]["accelerator"] == "cpu"
    assert training["run"]["seed"] == 19
    assert training["run"]["ckpt_path"] is None
    assert training["execution"]["post_fit_test"] is False
    assert cfg == original
    assert search_path.read_text(encoding="utf-8") == source


def test_formal_plan_has_98_search_and_18_independent_training_calls():
    repository = require_repository_root(ROOT)
    cfg = to_plain_dict(compose_config(ROOT / "configs", config_name="workflow/soh_baseline"))
    plan = WORKFLOW.describe_plan(cfg, repository)
    assert plan["search_training_calls"] == 98
    assert plan["final_training_calls"] == 18
    assert plan["total_training_calls"] == 116
    assert plan["search_seed"] not in plan["final_seeds"]
    assert plan["evaluation_stage"] == "test"
    selected = {
        "pinn": {"task.alpha": 0.01, "task.beta": 100.0},
        "pikan": {"task.alpha": 10.0, "task.beta": 0.1},
    }
    expanded = WORKFLOW.training_experiment(cfg, selected)
    observed = set()
    for job in expanded["experiment"]["jobs"]:
        model = job["name"].rsplit("_seed_", 1)[0]
        training = to_plain_dict(compose_config(
            ROOT / "configs", config_name=job["config_name"], overrides=job["overrides"],
        ))
        observed.add((model, training["run"]["seed"]))
        assert training["run"]["ckpt_path"] is None
        assert training["execution"]["post_fit_test"] is False
        assert training["callbacks"]["model_checkpoint"]["monitor"] == "val/y/mse"
        assert training["callbacks"]["early_stopping"]["patience"] == (21 if model in selected else 11)
        assert training["task"]["lr_schedule"]["scheduler"]["total_epochs"] == 200
        for path, value in selected.get(model, {}).items():
            assert training["task"][path.removeprefix("task.")] == value
    assert observed == set(product(("mlp", "cnn", "kan", "transformer", "pinn", "pikan"), (0, 1, 2)))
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


def test_aggregation_does_not_force_pikan_to_win_or_drop_unavailable_seeds():
    rows = []
    for model, rmse, knee in (("mlp", 0.03, 2.0), ("pikan", 0.01, 5.0)):
        for seed in (0, 1, 2):
            rows.append({
                "model": model, "seed": seed,
                "mae": rmse, "mape": rmse, "mse": rmse**2,
                "rmse": rmse, "knee_error_percent": knee,
            })
    result = aggregate_baseline_runs(rows)
    assert result["claim"]["rmse_winners"] == ["pikan"]
    assert result["claim"]["knee_error_percent_winners"] == ["mlp"]
    assert result["claim"]["pikan_best_both"] is False
    rows[-1]["knee_error_percent"] = None
    result = aggregate_baseline_runs(rows)
    assert result["claim"]["pikan_best_both"] is None
    assert result["claim"]["knee_error_percent_winners"] is None
    one = aggregate_baseline_runs(rows[:1])
    assert one["models"][0]["rmse_std"] is None


@pytest.fixture(scope="module")
def baseline_workflow_run(tmp_path_factory):
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("formal_baseline")
    shutil.copytree(ROOT / "configs", root / "configs")
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "src").mkdir()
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
    build_dataset_version({
        "name": "hust_fixture", "version": "hust_battery_v001",
        "output_root": "data/processed/hust_battery_v001",
        "overwrite": False, "seed": 42,
        "adapter": {"_target_": "soh_pylut.data_build.adapters.soh.SOHAdapter"},
        "source": {"dataset": "HUST", "root": str(source)},
        "split": {"train": 0.5, "val": 0.25, "test": 0.25},
        "statistics": {},
    }, root=root)
    repository = require_repository_root(root)
    cfg = to_plain_dict(compose_config(root / "configs", config_name="workflow/soh_baseline"))
    cfg["baseline"]["seeds"] = [0]
    cfg["baseline"]["hpo_overrides"] = ["hpo.n_trials=2", "hpo.grid_values=[0.1,1.0]"]
    cfg["baseline"]["training_overrides"] = [
        "runtime=cpu", "trainer.max_epochs=1",
        "trainer.limit_train_batches=1", "trainer.limit_val_batches=1",
    ]
    result = WORKFLOW.run_baseline(cfg, context=repository)
    yield repository, result, cfg
    torch.set_num_threads(original_threads)


def test_real_workflow_search_freeze_then_test_and_export(baseline_workflow_run):
    repository, result, _ = baseline_workflow_run
    assert result["status"] == "success"
    assert result["planned_training_calls"] == 10
    frozen = read_yaml(result["frozen_manifest"])
    searched = read_yaml(result["search_result"])
    trained = read_yaml(result["training_result"])
    assert searched["name"] == "hust_loss_search"
    assert [(job["name"], job["type"]) for job in searched["jobs"]] == [
        ("pinn", "hpo"), ("pikan", "hpo"),
    ]
    search_dirs = set()
    for job in searched["jobs"]:
        assert len(job["result"]["trials"]) == 2
        assert job["result"]["best_value"] == min(trial["value"] for trial in job["result"]["trials"])
        for trial in job["result"]["trials"]:
            search_dirs.add(trial["run_dir"])
            assert read_yaml(Path(trial["run_dir"]) / "train_result.yaml")["metrics"]["test"] == []
    for job in trained["jobs"]:
        assert job["result"]["run_dir"] not in search_dirs
        assert job["result"]["metrics"]["test"] == []
        cfg = read_yaml(job["config_path"])
        assert cfg["execution"]["post_fit_test"] is False
        model = job["name"].rsplit("_seed_", 1)[0]
        if model in frozen["best_params"]:
            for path, value in frozen["best_params"][model].items():
                assert cfg["task"][path.removeprefix("task.")] == value
    assert len(frozen["candidates"]) == 6
    summary = read_yaml(result["evaluation_summary"])
    assert summary["stage"] == "test"
    assert len(summary["runs"]) == len(summary["models"]) == 6
    assert all(row["n_seeds"] == 1 and row["rmse_std"] is None for row in summary["models"])
    for row in summary["runs"]:
        assert row["count"] == 158
        assert row["knee_eligible_count"] == 2
        with Path(row["predictions"]).open(encoding="utf-8") as stream:
            points = list(csv.DictReader(stream))
        assert len(points) == 160
        assert sum(point["in_regression"] == "True" for point in points) == 158
        assert len({point["battery_index"] for point in points}) == 2
        assert points[-1]["cycle_index"] == "79"


def test_workflow_failure_stops_before_freeze(
    baseline_workflow_run, monkeypatch,
):
    repository, _, cfg = baseline_workflow_run
    cfg = deepcopy(cfg)
    cfg["experiment"]["name"] = "failed_validation"

    def failure(*args, **kwargs):
        raise RuntimeError("保留训练异常")

    monkeypatch.setattr(WORKFLOW, "run_experiment", failure)
    with pytest.raises(RuntimeError, match="保留训练异常"):
        WORKFLOW.run_baseline(cfg, context=repository)
    run_dir = next((repository.root / "runs/baseline/failed_validation").glob("*"))
    assert (run_dir / "config.yaml").is_file()
    assert not (run_dir / "frozen_models.yaml").exists()
    assert not (run_dir / "evaluation/summary.yaml").exists()


def test_resume_skips_completed_stages_and_jobs(baseline_workflow_run, monkeypatch):
    repository, result, cfg = baseline_workflow_run
    output_dir = Path(result["output_dir"])

    # 1. 所有阶段已完成时，resume 直接跳过全部 run_experiment 与评价。
    def should_not_run(*args, **kwargs):
        raise AssertionError("已完成阶段不应再次执行")

    monkeypatch.setattr(WORKFLOW, "run_experiment", should_not_run)
    monkeypatch.setattr(WORKFLOW, "export_baseline_comparison", should_not_run)
    resumed = WORKFLOW.run_baseline(cfg, context=repository, resume_dir=output_dir)
    assert resumed["status"] == "success"
    assert resumed["output_dir"] == str(output_dir)

    # 2. 模拟仅 Search 完成、Training 中断（删除 frozen_models.yaml 并把最后一个 job 标为 failed）。
    (output_dir / "frozen_models.yaml").unlink()
    final_result_path = Path(result["training_result"])
    final_state = read_yaml(final_result_path)
    final_state["status"] = "failed"
    final_state["jobs"][-1]["status"] = "failed"
    final_result_path.write_text(yaml.safe_dump(final_state, sort_keys=False), encoding="utf-8")

    monkeypatch.undo()
    executed_jobs = []
    original_run_job = __import__("soh_pylut.runners.experiment", fromlist=["_run_job"])._run_job

    def tracked_run_job(job, *args, **kwargs):
        executed_jobs.append(job["name"])
        return original_run_job(job, *args, **kwargs)

    monkeypatch.setattr("soh_pylut.runners.experiment._run_job", tracked_run_job)
    resumed = WORKFLOW.run_baseline(cfg, context=repository, resume_dir=output_dir)
    assert resumed["status"] == "success"
    assert executed_jobs == [final_state["jobs"][-1]["name"]]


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
