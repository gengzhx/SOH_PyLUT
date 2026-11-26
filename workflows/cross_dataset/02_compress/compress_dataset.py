"""阶段 3 通用实现：单数据集完整量化网格压缩与压缩前后（Dense PIKAN vs 压缩资产）统一评估。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

_CROSS_ROOT = Path(__file__).resolve().parents[1]
if str(_CROSS_ROOT) not in sys.path:
    sys.path.insert(0, str(_CROSS_ROOT))

from cross_common import prepare_workflow_dir
from soh_pylut.compression.artifacts import load_model_asset
from soh_pylut.compression.cost import representation_cost
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.evaluation.compression import evaluate_solution
from soh_pylut.evaluation.evaluator import merge_trajectory_parts
from soh_pylut.evaluation.postcalibration import METRICS
from soh_pylut.evaluation.trajectory import (
    summarize_trajectories_by_battery,
    summarize_trajectory_dynamics,
)
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.components import build_model
from soh_pylut.runners.matrix import run_matrix
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import read_yaml, write_csv, write_yaml


def _resolve_source_checkpoint(
    compress_cfg: Mapping[str, Any],
    repository: RepositoryContext,
) -> Path:
    if compress_cfg.get("source_checkpoint"):
        return resolve_path(repository.root, compress_cfg["source_checkpoint"])
    if compress_cfg.get("trained_model_index"):
        index = read_yaml(resolve_path(repository.root, compress_cfg["trained_model_index"]))
        return resolve_path(repository.root, index["best_checkpoint"])
    raise ValueError("set either compress.source_checkpoint or compress.trained_model_index")


def _evaluate_solution_with_dynamics(
    solution_u: torch.nn.Module,
    arrays: Mapping[str, np.ndarray],
    *,
    device: str,
    batch_size: int,
    oracle_samples: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    x1 = torch.from_numpy(arrays["x1"])
    y1 = torch.from_numpy(arrays["y1"])
    x2 = arrays["x2"]
    predicted, diagnostics = evaluate_solution(
        solution_u, x1, y1, batch_size=batch_size, oracle_samples=oracle_samples,
    )
    next_preds = []
    with torch.no_grad():
        for start in range(0, len(x2), batch_size):
            batch_x2 = torch.from_numpy(x2[start : start + batch_size]).to(device)
            next_preds.append(solution_u(batch_x2).cpu())

    count = len(predicted)
    trajectories = merge_trajectory_parts([{
        "battery_index": np.tile(arrays["battery_index"], 2),
        "cycle_index": np.concatenate((arrays["cycle_index1"], arrays["cycle_index2"])),
        "y_true": np.concatenate((arrays["y1"], arrays["y2"])).reshape(-1),
        "y_pred": np.concatenate((predicted.numpy(), torch.cat(next_preds).numpy())).reshape(-1),
        "in_regression": np.concatenate((np.ones(count, dtype=bool), np.zeros(count, dtype=bool))),
    }])
    per_battery = summarize_trajectories_by_battery(trajectories)
    dynamics = summarize_trajectory_dynamics(per_battery)
    return {**diagnostics["metrics"], **dynamics}, per_battery


def run_compress_dataset(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """执行完整压缩网格转换，并在指定 splits 上对比压缩前 Dense PIKAN 与压缩后模型性能。"""
    repository = context if context is not None else require_repository_root()
    output, resolved_cfg = prepare_workflow_dir(cfg, repository, resume_dir)

    dataset = str(resolved_cfg["dataset"])
    compress_cfg = resolved_cfg["compress"]
    checkpoint = _resolve_source_checkpoint(compress_cfg, repository)

    index_path = output / "compressed_models.yaml"
    if index_path.is_file():
        models = read_yaml(index_path)["models"]
    else:
        matrix_cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=compress_cfg["matrix_config"],
            overrides=compress_cfg.get("overrides", []),
        ))["matrix"]
        matrix_cfg["fixed_overrides"] = [
            *matrix_cfg.get("fixed_overrides", []),
            f"run.path={output / 'compression_runs'}",
            f"source.checkpoint={checkpoint}",
            f"compression.device={compress_cfg['device']}",
        ]
        matrix_res = run_matrix(matrix_cfg, context=repository, resume_dir=output / "matrix")

        models = []
        for record in matrix_res["records"]:
            params = record["params"]
            retention = params["compression.retention_percentage"]
            resolution = params["compression.resolution"]
            bitwidth = params["compression.quantization_bit"]
            tag = f"M{retention:g}_R{resolution}_B{'float' if bitwidth is None else bitwidth}"
            models.append({
                "tag": tag,
                "retention": retention,
                "resolution": resolution,
                "bitwidth": bitwidth,
                "run_dir": record["run_dir"],
                "asset": record["artifact"],
            })
        write_yaml(
            index_path,
            {"dataset": dataset, "source_checkpoint": str(checkpoint), "models": models},
        )

    eval_cfg = resolved_cfg.get("evaluation", {})
    eval_outputs: dict[str, Any] = {}
    if eval_cfg.get("enabled", True):
        source_cfg = read_yaml(checkpoint.parent.parent / "config.yaml")
        dataset_root = resolve_path(repository.root, source_cfg["data"]["dataset_root"])
        device = str(eval_cfg["device"])
        batch_size = int(eval_cfg["batch_size"])
        oracle_samples = int(eval_cfg["oracle_samples"])
        max_pairs = eval_cfg.get("max_pairs")

        dense_model = build_model(source_cfg["model"])
        initialize_model(dense_model, checkpoint, checkpoint_prefix="model.")
        dense_model.to(device).eval()

        for split in eval_cfg.get("splits", ["val", "test"]):
            raw = read_soh_split(dataset_root, split)
            arrays = {key: value[:max_pairs] for key, value in raw.items()}

            dense_metrics, dense_batteries = _evaluate_solution_with_dynamics(
                dense_model.solution_u,
                arrays,
                device=device,
                batch_size=batch_size,
                oracle_samples=oracle_samples,
            )
            dense_row = {
                "dataset": dataset,
                "tag": "dense_pikan",
                "representation": "dense_pikan",
                "split": split,
                "retention": 100.0,
                "resolution": None,
                "bitwidth": None,
                **dense_metrics,
                "active_edge_count": None,
                "deployment_tensor_bytes": None,
                "asset": str(checkpoint),
            }

            rows = [dense_row]
            per_battery_rows = [
                {"dataset": dataset, "tag": "dense_pikan", "split": split, **b}
                for b in dense_batteries
            ]
            degradation_rows = []

            for item in models:
                model = load_model_asset(item["asset"], device=device)
                model.eval()
                metrics, batteries = _evaluate_solution_with_dynamics(
                    model.solution_u,
                    arrays,
                    device=device,
                    batch_size=batch_size,
                    oracle_samples=oracle_samples,
                )
                cost = (
                    representation_cost(model.solution_u)
                    if isinstance(model.solution_u, (CompactKAN, LUTKAN))
                    else {}
                )
                row = {
                    "dataset": dataset,
                    "tag": item["tag"],
                    "representation": "float_lut" if item["bitwidth"] is None else f"quantized_b{item['bitwidth']}",
                    "split": split,
                    "retention": item["retention"],
                    "resolution": item["resolution"],
                    "bitwidth": item["bitwidth"],
                    **metrics,
                    "active_edge_count": cost.get("active_edge_count"),
                    "deployment_tensor_bytes": cost.get("deployment_tensor_bytes"),
                    "asset": item["asset"],
                }
                rows.append(row)
                per_battery_rows.extend(
                    {"dataset": dataset, "tag": item["tag"], "split": split, **b}
                    for b in batteries
                )
                degradation_rows.append({
                    "dataset": dataset,
                    "tag": item["tag"],
                    "split": split,
                    "retention": item["retention"],
                    "resolution": item["resolution"],
                    "bitwidth": item["bitwidth"],
                    **{
                        f"{metric}_delta_vs_dense": (
                            row[metric] - dense_row[metric]
                            if row[metric] is not None and dense_row[metric] is not None
                            else None
                        )
                        for metric in METRICS
                    },
                })

            split_dir = output / "evaluation" / split
            split_dir.mkdir(parents=True, exist_ok=True)
            write_csv(split_dir / "summary.csv", rows)
            write_yaml(split_dir / "summary.yaml", rows)
            write_csv(split_dir / "per_battery_metrics.csv", per_battery_rows)
            write_csv(split_dir / "compression_degradation.csv", degradation_rows)
            eval_outputs[split] = {
                "model_count": len(rows),
                "summary_csv": str(split_dir / "summary.csv"),
                "summary_yaml": str(split_dir / "summary.yaml"),
                "per_battery_csv": str(split_dir / "per_battery_metrics.csv"),
                "degradation_csv": str(split_dir / "compression_degradation.csv"),
            }

    return {
        "status": "success",
        "dataset": dataset,
        "output_dir": str(output),
        "compressed_count": len(models),
        "compression_index": str(index_path),
        "evaluation": eval_outputs,
    }
