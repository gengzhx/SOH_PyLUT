"""Repository root validation and operation-neutral RuntimePlan construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from datetime import UTC, datetime
from uuid import uuid4
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root

@dataclass(frozen=True)
class RepositoryContext:
    """一个 operation 可访问的 repository root 与路径严格性边界。"""

    root: Path
    cwd: Path
    markers: tuple[str, ...]
    allow_absolute_paths: bool = True
    config_overrides: tuple[str, ...] | None = None

@dataclass(frozen=True)
class RunContext:
    root: Path
    path: Path
    checkpoint_path: Path | None


def require_repository_root(cwd: str | Path | None = None) -> RepositoryContext:
    """验证 public CLI 仅从包含 pyproject/configs/src 的根目录调用。"""
    current = Path.cwd() if cwd is None else Path(cwd) 
    root = current.resolve()
    required = ("pyproject.toml", "configs", "src")
    missing = [marker for marker in required if not (root / marker).exists()]
    if missing:
        raise RuntimeError(f"commands must run from repository root; missing: {', '.join(missing)}")
    return RepositoryContext(root=root, cwd=current.resolve(), markers=required, allow_absolute_paths=False)


def prepare_run(
    cfg: Mapping[str, Any],
    context: RepositoryContext | None = None,
) -> RunContext:
    """根据已解析配置准备运行目录，不重新解析或修改配置。

    续训路径约定：
        <原运行目录>/checkpoints/<checkpoint>.ckpt
    """
    root = (
        context.root if context is not None else Path.cwd()
    ).resolve()

    allow_absolute = (
        context.allow_absolute_paths
        if context is not None
        else True
    )

    run_cfg = cfg["run"]
    raw_checkpoint = run_cfg.get("ckpt_path")

    checkpoint_path: Path | None = None

    if raw_checkpoint is not None:
        checkpoint_path = resolve_under_root(
            root,
            raw_checkpoint,
            allowed_root=RUNS_ROOT,
            field="run.ckpt_path",
            allow_absolute=allow_absolute,
        )

        # 按上述目录契约，续训沿用原运行目录。
        run_path = checkpoint_path.parent.parent
    else:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        run_name = f"{timestamp}-{uuid4().hex[:8]}"

        run_path = resolve_under_root(
            root,
            Path(run_cfg["path"])
            / run_cfg["experiment"]
            / run_name,
            allowed_root=RUNS_ROOT,
            field="run.path",
            allow_absolute=allow_absolute,
        )

    run_path.mkdir(
        parents=True,
        exist_ok=checkpoint_path is not None,
    )

    return RunContext(
        root=root,
        path=run_path,
        checkpoint_path=checkpoint_path,
    )