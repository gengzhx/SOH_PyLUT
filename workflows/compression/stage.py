from copy import deepcopy
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch

from soh_pylut.compression.artifacts import load_model_asset
from soh_pylut.compression.cost import representation_cost
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.evaluation.compression import evaluate_solution
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.compress import run_compress
from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml


def prepare_compression(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    resume_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """创建工作流输出目录并保存配置快照；续跑时直接读取原快照。"""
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
    write_yaml(output / "config.yaml", cfg)
    return output, deepcopy(cfg)


def run_compression_grid_stage(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    output: Path,
) -> list[dict[str, Any]]:
    """阶段一：按网格组合批量执行 run_compress，汇总产出资产清单。"""
    index_path = output / "compressed_models.yaml"
    if index_path.is_file():
        return read_yaml(index_path)["models"]

    grid = cfg["grid"]
    runs_dir = output / "compression_runs"
    models: list[dict[str, Any]] = []

    for retention, resolution, bitwidth in product(
        grid["retention"], grid["resolution"], grid["bitwidth"],
    ):
        bit_str = "null" if bitwidth is None else str(bitwidth)
        tag = f"M{retention:g}_R{resolution}_B{'float' if bitwidth is None else bitwidth}"
        task_cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=cfg["task_config"],
            overrides=[
                f"run.path={runs_dir}",
                f"run.experiment={tag}",
                f"source.checkpoint={cfg['source_checkpoint']}",
                f"compression.device={cfg['device']}",
                f"compression.retention_percentage={retention}",
                f"compression.resolution={resolution}",
                f"compression.quantization_bit={bit_str}",
            ],
        ))
        res = run_compress(task_cfg, context=repository)
        models.append({
            "tag": tag,
            "retention": retention,
            "resolution": resolution,
            "bitwidth": bitwidth,
            "run_dir": res["run_dir"],
            "manifest": res["manifest"],
        })

    write_yaml(index_path, {"models": models})
    return models


def run_evaluation_stage(
    eval_cfg: dict[str, Any],
    source_checkpoint: str,
    models: list[dict[str, Any]],
    repository: RepositoryContext,
    output: Path,
) -> list[dict[str, Any]]:
    """阶段二：加载所有压缩资产，在指定 split 上统一评测并保存 CSV/YAML 表格。"""
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = resolve_path(repository.root, source_checkpoint)
    source_cfg = read_yaml(checkpoint.parent.parent / "config.yaml")
    dataset = repository.root / source_cfg["data"]["dataset_root"]

    split = eval_cfg["split"]
    max_pairs = eval_cfg.get("max_pairs")
    split_data = {
        key: torch.from_numpy(value[:max_pairs])
        for key, value in read_soh_split(dataset, split, ("x1", "y1")).items()
    }

    rows: list[dict[str, Any]] = []
    for item in models:
        model, _ = load_model_asset(item["manifest"], device=eval_cfg["device"])
        _, evaluated = evaluate_solution(
            model.solution_u,
            split_data["x1"],
            split_data["y1"],
            batch_size=eval_cfg["batch_size"],
            oracle_samples=eval_cfg["oracle_samples"],
        )
        cost = (
            representation_cost(model.solution_u)
            if isinstance(model.solution_u, (CompactKAN, LUTKAN))
            else {}
        )
        rows.append({
            "tag": item["tag"],
            "split": split,
            "retention": item["retention"],
            "resolution": item["resolution"],
            "bitwidth": item["bitwidth"],
            **evaluated["metrics"],
            "active_edge_count": cost.get("active_edge_count"),
            "deployment_tensor_bytes": cost.get("deployment_tensor_bytes"),
            "manifest": item["manifest"],
        })

    write_csv(output / "summary.csv", rows)
    write_yaml(output / "summary.yaml", rows)
    return rows