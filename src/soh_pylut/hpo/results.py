"""HPO 结果的数据结构、组装与保存。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import optuna

from soh_pylut.runtime.results import TrainResult
from soh_pylut.utils.io import write_yaml


class HpoTrialSummary(TypedDict):
    """单个 trial 的轻量摘要。"""

    number: int
    state: str
    value: float | None
    params: dict[str, Any]
    run_dir: str | None


class HpoResult(TypedDict):
    """一次搜索正常完成后的可序列化结果。"""

    schema_version: Literal["hpo-result-v1"]
    status: Literal["success"]
    study_name: str
    direction: str
    output_dir: str
    best_trial_number: int
    best_value: float
    best_params: dict[str, Any]
    best_train_config: dict[str, Any]
    best_train_config_path: str
    best_train_result: TrainResult
    trials: list[HpoTrialSummary]


def collect_hpo_result(
    study: optuna.Study,
    *,
    output_dir: Path,
) -> HpoResult:
    """汇总单目标搜索结果，不创建目录或写入文件。

    Args:
        study:
            已完成 optimize 调用的 Optuna Study。
            runner 应将 train_config 和 train_result 写入
            每个正常完成 trial 的 user_attrs。
        output_dir:
            此次搜索的产物目录。

    Returns:
        包含最优参数、实际训练配置和各 trial 摘要的字典。

    Raises:
        没有完成的 trial 时，study.best_trial 的异常直接传播。
        最优 trial 缺少约定的 user_attrs 时，KeyError 直接传播。
    """
    best_trial = study.best_trial

    trials: list[HpoTrialSummary] = []

    for trial in study.get_trials():
        train_result = trial.user_attrs.get("train_result", {})

        trials.append(
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": dict(trial.params),
                # 剪枝 trial 未正常返回 TrainResult，目录可为 None。
                "run_dir": train_result.get("run_dir"),
            }
        )

    return {
        "schema_version": "hpo-result-v1",
        "status": "success",
        "study_name": study.study_name,
        "direction": study.direction.name.lower(),
        "output_dir": str(output_dir),
        "best_trial_number": best_trial.number,
        # 单目标的 best_trial 是具有目标值的 COMPLETE trial。
        "best_value": cast(float, best_trial.value),
        "best_params": dict(best_trial.params),
        "best_train_config": best_trial.user_attrs["train_config"],
        "best_train_config_path": str(
            output_dir / "best_train_config.yaml"
        ),
        "best_train_result": best_trial.user_attrs["train_result"],
        "trials": trials,
    }


def save_hpo_result(
    result: HpoResult,
    output_dir: Path,
) -> None:
    """创建搜索目录，并保存最优参数、训练配置和结果摘要。

    Args:
        result:
            collect_hpo_result 返回的结果。
        output_dir:
            尚未创建的独立搜索目录。

    Returns:
        None。

    Raises:
        目录已存在或文件写入失败时，异常直接传播。
        每个文件分别原子写入，不保证三个文件构成整体事务。
    """
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_yaml(
        output_dir / "best_params.yaml",
        result["best_params"],
    )

    write_yaml(
        output_dir / "best_train_config.yaml",
        result["best_train_config"],
    )

    # 最后保存摘要，避免前两个文件写入失败后仍留下完整结果摘要。
    write_yaml(
        output_dir / "hpo_result.yaml",
        dict(result),
    )