"""将声明式搜索空间转换为当前 trial 的参数。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import optuna


def suggest_parameters(
    trial: optuna.Trial,
    search_space: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """根据搜索空间为当前 trial 采样参数。

    Args:
        trial:
            当前 Optuna trial。
        search_space:
            键为训练配置点路径，值包含 type 及采样选项。
            float/int 的其余字段直接传给对应 suggest 方法；
            categorical 使用 choices 字段。

    Returns:
        {训练配置点路径: 当前 trial 的采样值}。

    Raises:
        未支持的 type 产生 KeyError。
        采样选项错误由 Optuna 或 Python 原生异常报告。
    """
    suggesters: dict[str, Callable[..., Any]] = {
        "float": trial.suggest_float,
        "int": trial.suggest_int,
        "categorical": trial.suggest_categorical,
    } #这个字典的键为数值类型，值为trail类的函数，函数返回的是一个建议值

    parameters: dict[str, Any] = {}

    for path, specification in search_space.items():
        options = dict(specification)
        parameter_type = options.pop("type")

        parameters[path] = suggesters[parameter_type](
            path,
            **options,
        ) #调用对应数据类型的trail函数来生成对应参数的一个建议值，并添加到参数配置中来。

    return parameters