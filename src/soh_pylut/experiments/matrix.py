"""通用实验矩阵展开、参数记录组装与结果持久化。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from typing import Any

from soh_pylut.experiments.results import ExperimentResult
from soh_pylut.utils.io import write_yaml


def _format_override_value(value: Any) -> str:
    """将 Python 参数值编码为可被 Hydra 安全解析的覆盖字符串。"""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value)


def _normalize_grids(grids: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Sequence[Any]]] | None) -> list[Mapping[str, Sequence[Any]]]:
    if not grids:
        return [{}]
    if isinstance(grids, Mapping):
        return [grids]
    return list(grids)


def _flatten_grid(grid: Mapping[str, Any], prefix: str = "") -> dict[str, Sequence[Any]]:
    """将嵌套的网格字典展平为点号分隔的 Hydra 路径键。"""
    flat: dict[str, Sequence[Any]] = {}
    for key, value in grid.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            flat.update(_flatten_grid(value, path))
        else:
            flat[path] = value
    return flat


def _iter_grid_combos(grids: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """展开多个子网格的笛卡尔积并集，按完整参数签名去重（保持首次出现顺序）。"""
    combos: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()

    for raw_grid in grids:
        grid = _flatten_grid(raw_grid)
        if not grid:
            signature: tuple[tuple[str, str], ...] = ()
            if signature not in seen:
                seen.add(signature)
                combos.append({})
            continue

        keys = list(grid.keys())
        for values in product(*(grid[key] for key in keys)):
            combo = dict(zip(keys, values))
            signature = tuple(
                (key, json.dumps(combo[key], sort_keys=True))
                for key in sorted(keys)
            )
            if signature not in seen:
                seen.add(signature)
                combos.append(combo)

    return combos


def expand_matrix_jobs(
    cfg: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """将 items × grids 展开为标准 experiment.jobs 清单与对齐的参数元数据列表。

    Returns:
        (jobs, param_records):
            - jobs: 可直接传给 run_experiment 的任务列表。
            - param_records: 与 jobs 等长且按索引对齐的扁平参数字典列表。
    """
    job_type = cfg.get("job_type", "train")
    config_name = cfg["config_name"]
    fixed_overrides = list(cfg.get("fixed_overrides", []))
    raw_items = list(cfg.get("items") or [{}])
    combos = _iter_grid_combos(_normalize_grids(cfg.get("grids")))

    jobs: list[dict[str, Any]] = []
    param_records: list[dict[str, Any]] = []

    for item_index, item in enumerate(raw_items):
        item_id = item.get("id")
        item_overrides = list(item.get("overrides", []))
        item_metadata = deepcopy(dict(item.get("metadata", {})))

        for combo in combos:
            index = len(jobs)
            prefix = item_id if item_id is not None else (f"item{item_index:03d}" if len(raw_items) > 1 else "job")
            name = f"{prefix}__{index:04d}"

            grid_overrides = [
                f"{key}={_format_override_value(value)}"
                for key, value in combo.items()
            ]
            jobs.append({
                "name": name,
                "type": job_type,
                "config_name": config_name,
                "overrides": [*fixed_overrides, *item_overrides, *grid_overrides],
            })
            param_records.append({**item_metadata, **deepcopy(combo)})

    return jobs, param_records


def collect_matrix_records(
    exp_result: ExperimentResult,
    param_records: Sequence[Mapping[str, Any]],
    artifacts: Sequence[str | Path | None] | None = None,
) -> list[dict[str, Any]]:
    """将 ExperimentResult.jobs 与 param_records、artifact 路径按索引合并。"""
    records: list[dict[str, Any]] = []
    for index, job in enumerate(exp_result["jobs"]):
        result = job.get("result") or {}
        artifact = artifacts[index] if artifacts is not None else result.get("asset")
        records.append({
            "index": job["index"],
            "name": job["name"],
            "status": job["status"],
            "params": deepcopy(dict(param_records[index])),
            "config_path": job["config_path"],
            "run_dir": result.get("run_dir"),
            "checkpoint": result.get("best_checkpoint"),
            "artifact": str(artifact) if artifact is not None else None,
            "error": deepcopy(job["error"]),
        })
    return records


def save_matrix_result(result: Mapping[str, Any], output_dir: Path) -> Path:
    """将矩阵执行结果原子保存为 matrix_result.yaml。"""
    return write_yaml(output_dir / "matrix_result.yaml", dict(result))