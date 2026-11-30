"""各阶段工作流共用的目录快照、CLI 解析与压缩标签规范化工具。"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_yaml


def prepare_workflow_dir(
    cfg: Mapping[str, Any],
    repository: RepositoryContext,
    resume_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """创建工作流目录并保存 config.yaml 快照；续跑时直接读取原快照。"""
    if resume_dir is not None:
        output = resolve_path(repository.root, resume_dir)
        return output, read_yaml(output / "config.yaml")

    workflow = cfg["workflow"]
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{timestamp}-{uuid4().hex[:8]}"
    output = resolve_path(
        repository.root,
        Path(workflow["output_dir"]) / workflow["name"] / run_id,
    )
    output.mkdir(parents=True, exist_ok=False)
    copied = deepcopy(dict(cfg))
    write_yaml(output / "config.yaml", copied)
    return output, copied


def run_workflow_cli(
    runner: Callable[..., dict[str, Any]],
    *,
    default_config_name: str,
    description: str,
) -> None:
    """统一解析 --config-name / --resume / Hydra 覆盖项并打印 YAML 结果。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config-name", default=default_config_name)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repository = require_repository_root()
    cfg: dict[str, Any] = {}
    if args.resume is None:
        cfg = to_plain_dict(
            compose_config(
                repository.root / "configs",
                config_name=args.config_name,
                overrides=args.overrides,
            )
        )

    result = runner(cfg, context=repository, resume_dir=args.resume)
    print(yaml.safe_dump(result, allow_unicode=True, sort_keys=False), end="")


def format_compression_tag(
    retention: float | None,
    resolution: int | None,
    bitwidth: int | None,
) -> tuple[str, str]:
    """统一生成无歧义的压缩资产 tag 与压缩类别（compression_type）。"""
    ret = 100.0 if retention is None else float(retention)
    if resolution is None and bitwidth is None:
        return f"prune_M{ret:g}", "prune_only"
    if resolution is None and bitwidth is not None:
        if ret < 100.0:
            return f"prune_M{ret:g}_quant_B{int(bitwidth)}", "prune_quant"
        return f"quant_B{int(bitwidth)}", "quant_only"
    res = int(resolution)
    if bitwidth is None:
        comp_type = "lut_only" if ret == 100.0 else "float_lut"
        return f"M{ret:g}_R{res}_Bfloat", comp_type
    return f"M{ret:g}_R{res}_B{int(bitwidth)}", "mrb_quant_lut"


def infer_compression_type(entry: Mapping[str, Any]) -> str:
    """兼容读取旧版 compressed_models.yaml：优先取 compression_type，否则由参数推断。"""
    explicit = entry.get("compression_type")
    if explicit:
        return str(explicit)
    _, inferred = format_compression_tag(
        entry.get("retention"),
        entry.get("resolution"),
        entry.get("bitwidth"),
    )
    return inferred
