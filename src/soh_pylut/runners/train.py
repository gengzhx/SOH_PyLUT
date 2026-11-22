"""单次训练的统一编排入口。

CLI、HPO 和实验矩阵均调用本入口。
本模块不解释具体 batch、模型输出、loss 或 metric 语义。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lightning.pytorch import Callback, seed_everything

from soh_pylut.runners.components import (
    build_datamodule,
    build_model,
    build_task,
)
from soh_pylut.runners.lightning_state import (
    collect_selection,
    require_best_checkpoint,
    require_not_interrupted,
    snapshot_metrics,
)
from soh_pylut.runners.trainer_factory import build_trainer
from soh_pylut.runtime.context import (
    RepositoryContext,
    prepare_run,
)
from soh_pylut.runtime.results import (
    TrainResult,
    collect_training_result,
    save_training_result,
)
from soh_pylut.utils.io import write_yaml 
from soh_pylut.tracking.mlflow import open_tracking

def run_train(
    cfg: dict[str, Any],
    context: RepositoryContext | None = None,
    *,
    callbacks: Sequence[Callback] = (),
) -> TrainResult:
    """执行一次训练，并按配置对 best checkpoint 进行测试。

    Args:
        cfg:
            已完成 Hydra 组合的训练配置。
        context:
            仓库位置与路径策略；不提供时基于当前工作目录建立。
        callbacks:
            此次调用额外注入的 Callback，例如 Optuna pruning callback。

    Returns:
        可直接序列化的训练结果字典。

    Raises:
        配置、构建、训练、测试或 tracking 异常均向调用方传播。
        中断不得转换为成功结果。
    """
    # 1. 准备此次运行的路径、目录创建及构造 RunContext
    run = prepare_run(cfg, context) 
    if run.checkpoint_path is None or not (run.path / "config.yaml").exists():
        write_yaml(run.path / "config.yaml", cfg)
    # 2. 在构建随机组件之前设置 seed。
    seed_everything(
        cfg["run"]["seed"],
        workers=True,
    )

    # 3. Tracking 覆盖组件构建、训练、测试与结果保存。
    with open_tracking(cfg["tracking"], run) as tracking: #
        datamodule = build_datamodule(
            cfg["data"],
            run=run,
        ) #创建datamodule
        model = build_model(cfg["model"], run=run) #
        task = build_task(cfg["task"],model=model)

        bundle = build_trainer(
            cfg["trainer"],
            runtime_cfg=cfg["runtime"],
            callbacks_cfg=cfg["callbacks"],
            run=run,
            logger=tracking.logger,
            callbacks=tuple(callbacks),
        )
        trainer = bundle.trainer #

        # 4. DataModule 和 Task 的生命周期由 Lightning 驱动。
        trainer.fit(
            task,
            datamodule=datamodule,
            ckpt_path=run.checkpoint_path,
        ) #
        require_not_interrupted(trainer) #

        # 5. 必须在 test 之前保存 fit 指标快照。
        fit_metrics = snapshot_metrics(trainer.callback_metrics) #
        selection = collect_selection(bundle.selection_checkpoint) #
 
        # 6. 可选测试：只允许显式加载选出的 best checkpoint。
        test_metrics: list[dict[str, float]] = []

        if cfg["execution"]["post_fit_test"]:
            checkpoint = require_best_checkpoint(selection)

            raw_test_results = trainer.test(
                task,
                datamodule=datamodule,
                ckpt_path=checkpoint,
            )
            require_not_interrupted(trainer)

            test_metrics = [
                snapshot_metrics(metrics)
                for metrics in raw_test_results
            ]

            if not test_metrics:
                raise RuntimeError(
                    "已启用 post_fit_test，但测试没有产生结果"
                )

        # 7. 汇总并保存轻量结果。
        result = collect_training_result(
            run=run,
            fit_metrics=fit_metrics,
            test_metrics=test_metrics,
            selection=selection,
            mlflow_run_id=tracking.run_id,
        )

        save_training_result(result, run)
        tracking.log_summary(result)
        tracking.log_artifacts(run)

    # 只有 tracking 作用域正常结束后，调用才算正常返回。
    return result
