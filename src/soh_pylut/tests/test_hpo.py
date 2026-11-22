"""覆盖 HPO 配置分发、trial 隔离、剪枝及真实训练产物。"""

from copy import deepcopy
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import optuna
import pandas as pd
from omegaconf import OmegaConf
import pytest
import torch

from soh_pylut import cli
from soh_pylut.data_build.builder import run_data_build
from soh_pylut.data_build.schema import FEATURE_COLUMNS
from soh_pylut.hpo.pruning import OptunaPruningCallback
from soh_pylut.hpo.search_space import suggest_parameters
from soh_pylut.runners import hpo
from soh_pylut.runtime.context import require_repository_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml


@pytest.fixture
def repository(tmp_path):
    """复用真实配置，但将全部运行产物隔离在临时仓库。"""
    source_root = Path(__file__).resolve().parents[3]
    shutil.copytree(source_root / "configs", tmp_path / "configs")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    return require_repository_root(tmp_path)


@pytest.fixture
def hpo_config(repository):
    cfg = to_plain_dict(
        compose_config(
            repository.root / "configs",
            config_name="hpo/soh_mlp",
        )
    )
    cfg["hpo"]["n_trials"] = 2
    cfg["hpo"]["output_dir"] = "runs/hpo_test"
    cfg["hpo"]["overrides"].extend(
        [
            "runtime=cpu",
            "trainer.max_epochs=1",
            "trainer.limit_train_batches=1",
            "trainer.limit_val_batches=1",
            "trainer.enable_progress_bar=false",
            "trainer.enable_model_summary=false",
        ]
    )
    return cfg


@pytest.fixture
def grid_config(hpo_config):
    """用两个确定的候选值验证目标提取，避免依赖随机采样顺序。"""
    settings = hpo_config["hpo"]
    settings["sampler"] = {
        "_target_": "optuna.samplers.GridSampler",
        "search_space": {
            "task.optimizer.lr": [0.001, 0.01],
            "runtime.dataloader.num_workers": [0],
        },
        "seed": 42,
    }
    settings["search_space"] = {
        "task.optimizer.lr": {"type": "float", "low": 0.001, "high": 0.01},
        "runtime.dataloader.num_workers": {"type": "int", "low": 0, "high": 0},
    }
    # 基准值为 1，trial 覆盖为 0，验证插值确实在采样后解析。
    settings["overrides"].append("runtime.dataloader.num_workers=1")
    return hpo_config


@pytest.fixture
def training_stub(monkeypatch, repository):
    """只替换训练边界；保留真实 Hydra、Optuna 和结果保存逻辑。"""
    received = []

    def train(cfg, context=None, *, callbacks=()):
        assert context.root == repository.root
        received.append(deepcopy(cfg))
        lr = cfg["task"]["optimizer"]["lr"]
        # 模拟下游修改嵌套配置，后续 trial 不应受到影响。
        cfg["data"]["dataloader"]["train"]["shuffle"] = False
        return {
            "schema_version": "train-result-v1",
            "status": "success",
            "run_dir": str(repository.root / "runs" / f"stub-{len(received)}"),
            "metrics": {"fit": {"val_loss": 1.0 - lr}, "test": []},
            "selection": {"monitor": "val_loss", "mode": "min", "best_score": lr},
            "best_checkpoint": None,
            "last_checkpoint": None,
            "mlflow_run_id": None,
        }

    monkeypatch.setitem(hpo.STUDY_RUNNERS, "train", train)
    return received


@pytest.mark.parametrize(
    "arguments, expected_trials, expected_study",
    [
        ([], 20, "soh_mlp_lr"),
        (["hpo.n_trials=3"], 3, "soh_mlp_lr"),
        (["--config-name=hpo/soh_mlp"], 20, "soh_mlp_search"),
    ],
)
def test_hpo_cli_loads_default_or_named_config(
    repository, monkeypatch, arguments, expected_trials, expected_study
):
    handler = Mock(return_value={"status": "success"})
    monkeypatch.setattr(hpo, "run_hpo", handler)
    monkeypatch.chdir(repository.root)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["dlhpo", *arguments])

    assert cli.run_hpo() is None

    handler.assert_called_once()
    received = handler.call_args.args[0]["hpo"]
    assert received["n_trials"] == expected_trials
    assert received["study_name"] == expected_study
    assert handler.call_args.kwargs["context"].root == repository.root


def test_hpo_validate_only_does_not_start_search(repository, monkeypatch, capsys):
    handler = Mock()
    monkeypatch.setattr(hpo, "run_hpo", handler)
    monkeypatch.chdir(repository.root)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["dlhpo", "--validate-only"])

    assert cli.run_hpo() is None

    handler.assert_not_called()
    assert "validation_only: true" in capsys.readouterr().out
    assert not (repository.root / "runs").exists()


def test_hpo_python_entry_does_not_recompose(monkeypatch):
    cfg = {"hpo": {"n_trials": 2}}
    expected = {"status": "success"}
    handler = Mock(return_value=expected)
    monkeypatch.setattr(hpo, "run_hpo", handler)

    assert cli.run_hpo(cfg) is expected
    handler.assert_called_once_with(cfg, context=None)


def test_suggest_parameters_preserves_search_space():
    space = {
        "task.optimizer.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
        "model.width": {"type": "int", "low": 16, "high": 64, "step": 16},
        "data.batch_size": {"type": "categorical", "choices": [16, 32, 64]},
    }
    original = deepcopy(space)
    expected = {"task.optimizer.lr": 0.001, "model.width": 32, "data.batch_size": 64}

    assert suggest_parameters(optuna.trial.FixedTrial(expected), space) == expected
    assert space == original


@pytest.mark.parametrize(
    "objective, direction, expected_lr",
    [
        ("selection.best_score", "minimize", 0.001),
        ("metrics.fit.val_loss", "minimize", 0.01),
        ("selection.best_score", "maximize", 0.01),
    ],
)
def test_hpo_trial_isolation_objective_and_exports(
    repository, grid_config, training_stub, objective, direction, expected_lr
):
    grid_config["hpo"]["objective"] = objective
    grid_config["hpo"]["direction"] = direction

    result = hpo.run_hpo(grid_config, context=repository)

    assert len(training_stub) == 2
    for cfg in training_stub:
        assert cfg["execution"]["post_fit_test"] is False
        assert cfg["data"]["dataloader"]["num_workers"] == 0
        assert cfg["data"]["dataloader"]["train"]["shuffle"] is True
    assert result["best_params"]["task.optimizer.lr"] == expected_lr
    select_best = min if direction == "minimize" else max
    assert result["best_value"] == select_best(trial["value"] for trial in result["trials"])
    assert result["best_train_config"]["task"]["optimizer"]["lr"] == expected_lr
    assert result["best_train_config"]["data"]["dataloader"]["train"]["shuffle"] is True
    output = Path(result["output_dir"])
    assert read_yaml(output / "hpo_result.yaml") == result
    assert read_yaml(output / "best_params.yaml") == result["best_params"]
    assert read_yaml(output / "best_train_config.yaml") == result["best_train_config"]


def test_hpo_propagates_training_error(repository, grid_config, monkeypatch):
    failure = RuntimeError("训练失败原始异常")
    monkeypatch.setitem(hpo.STUDY_RUNNERS, "train", Mock(side_effect=failure))

    with pytest.raises(RuntimeError, match="训练失败原始异常") as error:
        hpo.run_hpo(grid_config, context=repository)

    assert error.value is failure
    assert not list(repository.root.glob("runs/**/hpo_result.yaml"))


def test_hpo_all_pruned_does_not_report_success(repository, grid_config, monkeypatch):
    train = Mock(side_effect=optuna.TrialPruned("测试剪枝"))
    monkeypatch.setitem(hpo.STUDY_RUNNERS, "train", train)

    with pytest.raises(ValueError, match="No trials are completed"):
        hpo.run_hpo(grid_config, context=repository)

    assert train.call_count == 2
    assert not list(repository.root.glob("runs/**/hpo_result.yaml"))


def test_hpo_continues_after_pruned_trial(
    repository, grid_config, training_stub, monkeypatch
):
    train = hpo.STUDY_RUNNERS["train"]
    attempts = 0

    def prune_first(cfg, context=None, *, callbacks=()):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise optuna.TrialPruned("只剪枝第一个 trial")
        return train(cfg, context=context, callbacks=callbacks)

    monkeypatch.setitem(hpo.STUDY_RUNNERS, "train", prune_first)

    result = hpo.run_hpo(grid_config, context=repository)

    assert [trial["state"] for trial in result["trials"]] == ["PRUNED", "COMPLETE"]
    assert result["trials"][0]["run_dir"] is None
    assert result["best_trial_number"] == 1
    assert len(training_stub) == 1


def test_pruning_callback_skips_sanity_check():
    trial = Mock()
    callback = OptunaPruningCallback(trial=trial, monitor="val_loss")

    callback.on_validation_end(SimpleNamespace(sanity_checking=True), None)

    trial.report.assert_not_called()
    trial.should_prune.assert_not_called()


def test_pruning_callback_reports_metric_and_prunes():
    study = optuna.create_study(pruner=optuna.pruners.ThresholdPruner(upper=1.0))

    def objective(trial):
        callback = OptunaPruningCallback(trial=trial, monitor="val_loss")
        trainer = SimpleNamespace(
            sanity_checking=False,
            current_epoch=0,
            callback_metrics={"val_loss": torch.tensor(2.0)},
        )
        callback.on_validation_end(trainer, None)
        pytest.fail("达到阈值后应当剪枝")

    study.optimize(objective, n_trials=1)

    assert study.trials[0].state is optuna.trial.TrialState.PRUNED
    assert study.trials[0].intermediate_values == {0: 2.0}


def test_hpo_runs_real_training_and_saves_checkpoints(repository, hpo_config):
    source = repository.root / "data" / "interim" / "HUST_data"
    source.mkdir(parents=True)
    for battery in range(6):
        position = np.arange(12, dtype=np.float64)
        frame = pd.DataFrame({
            name: index + 1 + position * (index + 1) * 0.01 + battery * 0.03
            for index, name in enumerate(FEATURE_COLUMNS)
        })
        frame["capacity"] = 1.1 * (0.99 - 0.005 * position - battery * 0.001)
        frame.to_csv(source / f"battery-{battery}.csv", index=False)

    build_cfg = to_plain_dict(
        compose_config(
            repository.root / "configs",
            config_name="build_dataset",
            overrides=[f"dataset_build.source.root={source}"],
        )
    )
    build_cfg["dataset_build"]["overwrite"] = False
    run_data_build(build_cfg, context=repository)

    result = hpo.run_hpo(hpo_config, context=repository)

    assert result["status"] == "success"
    assert len(result["trials"]) == 2
    assert len({trial["run_dir"] for trial in result["trials"]}) == 2
    assert result["best_value"] == min(trial["value"] for trial in result["trials"])
    for trial in result["trials"]:
        assert trial["state"] == "COMPLETE"
        assert math.isfinite(trial["value"])
        train_result = read_yaml(Path(trial["run_dir"]) / "train_result.yaml")
        assert train_result["metrics"]["test"] == []
        assert train_result["selection"]["best_score"] == trial["value"]
        assert Path(train_result["best_checkpoint"]).is_file()
        assert Path(train_result["last_checkpoint"]).is_file()
        checkpoint = torch.load(
            train_result["best_checkpoint"], map_location="cpu", weights_only=False
        )
        group = checkpoint["optimizer_states"][0]["param_groups"][0]
        sampled_lr = trial["params"]["task.optimizer.lr"]
        # 原始采样值必须精确保留；调度器乘除后的结果允许一个 float64 ULP。
        assert group["initial_lr"] == sampled_lr
        assert abs(group["lr"] - sampled_lr) <= math.ulp(sampled_lr)
    saved_cfg = read_yaml(Path(result["best_train_config_path"]))
    assert saved_cfg["execution"]["post_fit_test"] is False
    for path, value in result["best_params"].items():
        assert OmegaConf.select(OmegaConf.create(saved_cfg), path) == value
