"""构建 Trainer 及其配置组件，不创建 Logger 或 tracking 会话。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from hydra.utils import get_class, instantiate
from lightning.pytorch import Callback, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import Logger

from soh_pylut.runtime.context import RunContext


@dataclass(frozen=True)
class TrainerBundle:
    """Trainer 及用于提取模型选择结果的主 checkpoint callback。"""

    trainer: Trainer
    selection_checkpoint: ModelCheckpoint | None


def _build_configured_callbacks(
    callbacks_cfg: Mapping[str, Mapping[str, Any]],
    *,
    run: RunContext,
) -> tuple[list[Callback], ModelCheckpoint | None]:
    """实例化配置中的 Callback，并返回主 checkpoint callback。"""
    configured_callbacks: list[Callback] = []
    selection_checkpoint: ModelCheckpoint | None = None

    for spec in callbacks_cfg.values():
        options = dict(spec)
        callback_type = get_class(options["_target_"])

        # 在构造前注入默认目录，保留显式配置的 dirpath。
        if (
            issubclass(callback_type, ModelCheckpoint)
            and options.get("dirpath") is None
        ): #如果callback_type的类型是ModelCheckpoint并且没有指定保存路径的话，就将现在的保存路径注入到参数中，避免文件之间相互覆盖
            options["dirpath"] = str(run.path / "checkpoints") #

        callback = instantiate(options, _convert_="all")

        if isinstance(callback, ModelCheckpoint): #在循环中，第一个是ModelCheckpoint类型的callback会被选定为selection_checkpoint，但如果后面再次出现ModelCheckpoint类型的callback，就会报错
            if selection_checkpoint is not None:
                raise ValueError(
                    "callbacks 中存在多个 ModelCheckpoint；"
                    "必须明确主选择角色，不能按列表顺序自动选择"
                )
            selection_checkpoint = callback

        configured_callbacks.append(callback) #包括ModelCheckpoint在内的配置中的所有callback

    return configured_callbacks, selection_checkpoint


def build_trainer(
    trainer_cfg: Mapping[str, Any],
    *,
    callbacks_cfg: Mapping[str, Mapping[str, Any]],
    runtime_cfg: Mapping[str, Any],
    run: RunContext,
    logger: Logger | Literal[False] = False,
    callbacks: Sequence[Callback] = (),
) -> TrainerBundle:
    """根据配置、运行上下文及外部组件构建 Trainer。

    Args:
        trainer_cfg: Trainer 执行参数。
        callbacks_cfg: 根级 callbacks 配置中的具名 Callback 映射。
        runtime_cfg: 设备、精度及其他运行资源配置。
        run: 已准备好的运行上下文。
        logger: tracking 提供的 Logger；False 表示关闭 Logger。
        callbacks: 此次调用额外注入的 Callback 实例。

    Returns:
        Trainer 及配置中用于模型选择的 checkpoint callback。
    """
    configured_callbacks, selection_checkpoint = (
        _build_configured_callbacks(callbacks_cfg, run=run)
    )
    all_callbacks = [*configured_callbacks, *callbacks] #把配置文件生成的 configured_callbacks 与代码临时传入的 callbacks（比如进度条、特定的分析 hook 等）合并为最终列表。

    trainer_options = dict(trainer_cfg)

    # runtime 同时包含 DataLoader 配置，只传入 Trainer 使用的部分。
    for name in ("accelerator", "devices", "precision"):
        if name in runtime_cfg:
            trainer_options[name] = runtime_cfg[name]

    # 这些参数由运行框架拥有，不由 trainer 配置重复管理。
    trainer_options.update(
        logger=logger,
        default_root_dir=str(run.path),
        callbacks=all_callbacks,
    )

    # 未显式指定时，避免 Lightning 自动创建未被框架管理的 checkpoint。
    trainer_options.setdefault(
        "enable_checkpointing",
        any(
            isinstance(callback, ModelCheckpoint)
            for callback in all_callbacks
        ),
    )

    return TrainerBundle(
        trainer=Trainer(**trainer_options),
        selection_checkpoint=selection_checkpoint,
    )