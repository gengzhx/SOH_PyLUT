"""使用 Optuna 编排超参数搜索，不实现独立训练流程。"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import optuna
from hydra.utils import instantiate
from lightning.pytorch import Callback
from omegaconf import OmegaConf

from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.hpo.pruning import OptunaPruningCallback
from soh_pylut.hpo.results import (
    HpoResult,
    collect_hpo_result,
    save_hpo_result,
)
from soh_pylut.hpo.search_space import suggest_parameters
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import (
    RepositoryContext,
    require_repository_root,
)
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root



def run_hpo(
    cfg: dict[str, Any],
    context: RepositoryContext | None = None,
) -> HpoResult:
    """执行一次超参数搜索，并保存最优参数及对应训练配置。

    Args:
        cfg:
            已组合并解析的 HPO 配置，包含根级 hpo 节点。
        context:
            仓库位置与路径策略；不提供时基于当前工作目录建立。

    Returns:
        可序列化的搜索结果，包含最优 trial、参数和训练配置。

    Raises:
        配置组合、参数采样、训练或结果保存异常直接传播。
        TrialPruned 交由 Optuna 记录为剪枝状态。
        没有完成的 trial 时，不生成成功的最优结果。
    """
    repository = (
        context
        if context is not None
        else require_repository_root()
    ) #
    hpo_cfg = cfg["hpo"] #获取hpo超参数

    # 保留未解析的插值；采样参数写入后再解析完整训练配置。
    base_train_cfg = compose_config(
        repository.root / "configs",
        config_name=hpo_cfg["training_config"],
        overrides=hpo_cfg.get("overrides", []),
    )

    sampler = instantiate(
        hpo_cfg["sampler"],
        _convert_="all",
    ) #定义采样器

    pruner_cfg = hpo_cfg.get("pruner") #
    pruner = (
        optuna.pruners.NopPruner()
        if pruner_cfg is None
        else instantiate(pruner_cfg, _convert_="all")
    ) #定义剪枝器

    study = optuna.create_study(
        study_name=hpo_cfg["study_name"],
        direction=hpo_cfg["direction"],
        sampler=sampler,
        pruner=pruner,
    )

    def objective(trial: optuna.Trial) -> float:
        """构造独立训练配置，调用训练主干并返回目标值。"""
        parameters = suggest_parameters(
            trial,
            hpo_cfg["search_space"],
        ) #获取trial提供的建议配置值

        # 每个 trial 都从独立副本开始，避免配置相互污染。
        trial_cfg = deepcopy(base_train_cfg)

        for path, value in parameters.items():
            OmegaConf.update(
                trial_cfg,
                path,
                value,
                merge=False,
            ) #遍历建议配置，将值覆盖给train模板配置

        train_cfg = to_plain_dict(trial_cfg)#

        # 内存存储保留属性值的引用，独立快照不能被下游组件修改。
        trial.set_user_attr("train_config", deepcopy(train_cfg))

        callbacks: list[Callback] = []

        if pruner_cfg is not None: #只有配置了剪枝器，才添加剪枝 Callback。
            callbacks.append(
                OptunaPruningCallback(
                    trial=trial,
                    monitor=hpo_cfg["pruning_monitor"],
                )
            )

        train_result = run_train(
            train_cfg,
            context=repository,
            callbacks=callbacks,
        ) #调用runtrain来执行单次训练

        trial.set_user_attr("train_result", train_result)

        # 目标路径明确区分 selection.best_score 与 metrics.fit。
        value = OmegaConf.select(
            OmegaConf.create(train_result),
            hpo_cfg["objective"],
            throw_on_missing=True,
        ) #OmegaConf.create将普通字典转换为 OmegaConf 配置对象，OmegaConf.select按路径读取字段值，获取train_result中需要作为超参数训练指标的数据
        return float(value)

    # 串行执行，避免多个训练共享进程级随机状态和运行环境。
    # 不捕获普通训练异常，也不将失败转换为默认分数。
    study.optimize(
        objective,
        n_trials=hpo_cfg["n_trials"],
        timeout=hpo_cfg.get("timeout"),
        n_jobs=1,
        catch=(),
    ) #启动优化

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") #
    search_id = f"{timestamp}-{uuid4().hex[:8]}"

    output_dir = resolve_under_root(
        repository.root,
        (
            Path(hpo_cfg.get("output_dir", "runs/hpo")) #读取输出基础目录；没有配置时使用 runs/hpo
            / hpo_cfg["study_name"] #追加 Study 名称
            / search_id #追加本次搜索标识
        ),
        allowed_root=RUNS_ROOT, #要求最终路径位于仓库的 runs/ 范围内。
        field="hpo.output_dir",
        allow_absolute=repository.allow_absolute_paths,
    ) #构造搜索输出目录

    result = collect_hpo_result(
        study,
        output_dir=output_dir,
    ) #汇总、保存并返回
    save_hpo_result(result, output_dir)

    return result
