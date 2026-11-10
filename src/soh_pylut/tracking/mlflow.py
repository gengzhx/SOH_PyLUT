"""使用 Lightning 内置 MLFlowLogger 记录训练过程与结果。"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Generator, Literal

from lightning.pytorch.loggers import MLFlowLogger

from soh_pylut.runtime.context import RunContext
from soh_pylut.runtime.results import TrainResult


@dataclass(frozen=True)
class TrackingSession:
    """
    为 runner 提供 Logger、运行身份和最终结果记录接口。
    此类别仅在训练结束之后，将最终评估汇总提交给mlflow。
    对于训练过程中的实时曲线，则由lighting的原生机制调用mlflowlogger来记录
    """

    logger: MLFlowLogger | Literal[False] = False

    @property
    def run_id(self) -> str | None:
        """返回 MLflow run ID；关闭 tracking 时返回 None。"""
        return None if self.logger is False else self.logger.run_id

    def log_summary(self, result: TrainResult) -> None:
        """将 TrainResult 中的最终指标记录到独立的摘要命名空间。"""
        if self.logger is False:
            return

        metrics = {
            f"summary/fit/{name}": value
            for name, value in result["metrics"]["fit"].items()
        }

        for index, test_metrics in enumerate(result["metrics"]["test"]):
            metrics.update(
                {
                    f"summary/test/{index}/{name}": value
                    for name, value in test_metrics.items()
                }
            )

        best_score = result["selection"]["best_score"]
        if best_score is not None:
            metrics["summary/selection/best_score"] = best_score

        if metrics:
            self.logger.log_metrics(metrics, step=0)

    def log_artifacts(self, run: RunContext) -> None:
        """上传已保存的结果文件；checkpoint 由内置 Logger 上传。"""
        if self.logger is False:
            return

        self.logger.experiment.log_artifact(
            self.run_id,
            str(run.path / "train_result.yaml"),
        )


@contextmanager
def open_tracking(
    cfg: Mapping[str, Any],
    run: RunContext,
) -> Generator[TrackingSession]:
    """根据 tracking 配置和运行上下文，提供一次训练的记录接口。"""
    if not cfg["enabled"]:
        yield TrackingSession()
        return

    logger = MLFlowLogger(
        experiment_name=cfg["experiment_name"],
        run_name=run.path.name,
        tracking_uri=cfg["tracking_uri"],
        artifact_location=(
            run.root / cfg["artifact_location"]
        ).resolve().as_uri(),
        tags=dict(cfg.get("tags", {})),
        log_model=cfg["log_checkpoints"],
        synchronous=True,
    )

    try:
        # 提前触发 Logger 的惰性初始化，
        # 让组件构建阶段发生的异常也能归属到此次 run。
        _ = logger.run_id

        yield TrackingSession(logger=logger)

    except BaseException as error:
        status = (
            "KILLED"
            if isinstance(
                error,
                (KeyboardInterrupt, SystemExit, InterruptedError),
            )
            else "failed"
        )

        try:
            logger.finalize(status)
        except Exception as tracking_error:
            # 保留原异常类型，同时通过异常链暴露 tracking 错误。
            raise error from tracking_error

        raise

    else:
        logger.finalize("success")