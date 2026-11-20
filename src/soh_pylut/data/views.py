"""后校准的固定标签授权视图；不重新划分电池或拟合预处理。"""

import hashlib
import math
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.utils.io import file_hashe


INPUT_FIELDS = ("x1", "x2", "cycle_index1", "cycle_index2", "battery_index")
METHODS = ("none", "data_only", "data_physics", "physics_only", "physics_anchor")
UNLABELED_METHODS = ("physics_only", "physics_anchor")
ANCHOR_POLICY = "earliest_current_endpoint_per_physics_battery_per_role"


def select_training_batteries(
    battery_index: np.ndarray, *, count: int | None = None,
    indices: list[int] | None = None, seed: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """按精确数量或 split 内编号选训练电池，返回 pair mask 和选择身份。

    数量模式按独立于标签/训练 seed 的固定排名取前缀，使 1/2/3 块嵌套。
    不裁剪超出可用数量的请求，也不静默忽略无效编号。
    """
    available = np.unique(battery_index)
    if count is not None and indices is not None:
        raise ValueError("provide train_battery_count or train_battery_indices, not both")
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, Integral) or not 1 <= count <= len(available):
            raise ValueError(f"train_battery_count must be an integer in [1, {len(available)}]")
        ranked = sorted(available.tolist(), key=lambda index: (
            hashlib.sha256(f"{seed}\0train-battery\0{index}".encode()).digest(), index,
        ))
        selected = sorted(ranked[:count])
        mode = "count"
    elif indices is not None:
        if (
            not indices or any(isinstance(index, bool) or not isinstance(index, Integral) for index in indices)
            or len(set(indices)) != len(indices) or not set(indices).issubset(available.tolist())
        ):
            raise ValueError("train_battery_indices must contain unique, existing integer battery indices")
        selected = sorted(indices)
        mode = "indices"
    else:
        selected, mode = available.tolist(), "all"
    return np.isin(battery_index, selected), {
        "mode": mode, "requested_count": count,
        "requested_indices": sorted(indices) if indices is not None else None,
        "selection_seed": seed,
        "available_battery_count": len(available),
        "selected_battery_count": len(selected), "selected_battery_indices": selected,
        "selection_sha256": hashlib.sha256(np.asarray(selected, dtype=np.int64).tobytes()).hexdigest(),
    }


def label_masks(
    arrays: dict[str, np.ndarray], *, unit: str, fraction: float, seed: int, role: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """按固定排名取嵌套前缀，返回两个端点的授权 mask 及预算摘要。

    battery_index 只在当前数据版本、split 内有效。cycle 单位按
    (battery_index, cycle_index) 去重，不能将相邻 pair 重复计为两个标签。
    """
    if unit not in ("battery", "cycle") or not 0 <= fraction <= 1:
        raise ValueError("label_unit must be battery/cycle and label_fraction must be in [0, 1]")
    battery = arrays["battery_index"]
    endpoints = np.concatenate([
        np.column_stack((battery, arrays[f"cycle_index{end}"])) for end in (1, 2)
    ])
    unique, inverse = np.unique(endpoints, axis=0, return_inverse=True)
    units = np.unique(battery)[:, None] if unit == "battery" else unique
    rank = sorted(range(len(units)), key=lambda index: (
        hashlib.sha256(
            f"{seed}\0{role}\0{unit}\0{','.join(map(str, units[index]))}".encode()
        ).digest(),
        index,
    ))
    count = math.ceil(len(units) * fraction)
    selected = np.zeros(len(units), dtype=bool)
    selected[rank[:count]] = True
    if unit == "battery":
        mask = np.isin(endpoints[:, 0], units[selected, 0])
    else:
        mask = selected[inverse]
    first, second = np.split(mask, 2)
    labeled_keys = np.unique(endpoints[mask], axis=0)
    manifest = {
        "role": role, "label_unit": unit, "requested_label_fraction": fraction,
        "view_seed": seed, "unit_count": len(units), "selected_unit_count": count,
        "realized_unit_fraction": count / len(units) if len(units) else 0.0,
        "unique_cycle_count": len(unique), "unique_label_count": len(labeled_keys),
        "labeled_pair_count": int(np.count_nonzero(first | second)),
        "label_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
        "selected_batteries": np.unique(labeled_keys[:, 0]).tolist(),
    }
    return first, second, manifest


def build_physics_anchor_view(
    physics: dict[str, Tensor],
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """从完整无标签物理池取每块电池最早的 x1，返回固定输入及来源摘要。

    按 battery_index 排序；同一电池最早坐标并列时保留源池首个 pair。
    只使用输入、身份和循环坐标，不读取 SOH 标签或依据预测选锚点。
    """
    batteries = physics["battery_index"].cpu().numpy()
    cycles = physics["cycle_index1"].cpu().numpy()
    order = np.lexsort((np.arange(len(batteries)), cycles, batteries))
    _, first = np.unique(batteries[order], return_index=True)
    indices = torch.from_numpy(order[first])
    anchors = {
        key: physics[key][indices] for key in ("x1", "battery_index", "cycle_index1")
    }
    return anchors, {
        "policy": ANCHOR_POLICY,
        "count": len(indices),
        "battery_indices": anchors["battery_index"].tolist(),
        "cycle_indices": anchors["cycle_index1"].tolist(),
        "input_sha256": hashlib.sha256(anchors["x1"].contiguous().numpy().tobytes()).hexdigest(),
        "target_source": "configured_soh_prior_not_measured_labels",
    }


def read_calibration_view(
    root: Path, role: str, *, method: str, label_unit: str,
    label_fraction: float | None, view_seed: int,
    train_battery_count: int | None = None, train_battery_indices: list[int] | None = None,
    battery_selection_seed: int = 0, physics_scope: str = "selected",
) -> tuple[dict[str, dict[str, Tensor]], dict[str, Any]]:
    """物化单个 Train/Val 视图，物理池不构造 y，零标签路径从不索引 NPZ 的 y 键。

    非零预算的数据准备需要读取原 split 的整块标签数组，但仅将授权元素
    复制到监督池；未授权端点填零并由 mask 排除，不向训练暴露其真实值。
    """
    if role not in ("train", "val"):
        raise ValueError("calibration views only authorize train/val")
    if method not in METHODS[1:]:
        raise ValueError(f"unknown training method: {method}")
    unlabeled = method in UNLABELED_METHODS
    if label_fraction is None:
        label_fraction = 0.0 if unlabeled else 1.0
    if unlabeled and label_fraction != 0:
        raise ValueError(f"{method} requires label_fraction=0")
    if not unlabeled and label_fraction <= 0:
        raise ValueError("supervised calibration requires a positive label_fraction")
    if physics_scope not in ("selected", "all_train"):
        raise ValueError("physics_scope must be selected or all_train")
    source = read_soh_split(root, role, INPUT_FIELDS)
    # Val 的身份和输入独立于训练子集；不能将 split 内同号电池误当作同一实体。
    selection_mask, selection = select_training_batteries(
        source["battery_index"],
        count=train_battery_count if role == "train" else None,
        indices=train_battery_indices if role == "train" else None,
        seed=battery_selection_seed if role == "train" else 0,
    )
    source_indices = np.flatnonzero(selection_mask)
    arrays = {key: value[selection_mask] for key, value in source.items()}
    first, second, manifest = label_masks(
        arrays, unit=label_unit, fraction=label_fraction, seed=view_seed, role=role,
    )
    pools = {}
    if not unlabeled:
        keep = first | second
        labels = read_soh_split(root, role, ("y1", "y2"))
        supervised = {
            key: torch.from_numpy(value[keep].copy()) for key, value in arrays.items()
        }
        for end, mask in ((1, first), (2, second)):
            values = np.zeros(
                (len(source_indices), *labels[f"y{end}"].shape[1:]),
                dtype=labels[f"y{end}"].dtype,
            )
            values[mask] = labels[f"y{end}"][source_indices[mask]]
            supervised[f"y{end}"] = torch.from_numpy(values[keep])
            supervised[f"mask{end}"] = torch.from_numpy(mask[keep])
        pools["data"] = supervised
    if method != "data_only":
        physics_arrays = source if role == "train" and physics_scope == "all_train" else arrays
        pools["physics"] = {
            key: torch.from_numpy(value) for key, value in physics_arrays.items()
        }
    manifest.update({
        "schema_version": "soh-calibration-view-v2",
        "source_npz_sha256": file_hashe(root / role / f"{role}.npz"),
        "source_pair_count": len(source["x1"]), "eligible_pair_count": len(arrays["x1"]),
        "battery_selection": selection,
        "label_budget_population": "selected_train_batteries" if role == "train" else "original_val",
        "physics_scope": physics_scope if role == "train" else "full_split",
        "data_battery_indices": (
            torch.unique(pools["data"]["battery_index"]).tolist() if "data" in pools else []
        ),
        "physics_battery_indices": (
            torch.unique(pools["physics"]["battery_index"]).tolist() if "physics" in pools else []
        ),
        "physics_pair_count": len(pools["physics"]["x1"]) if "physics" in pools else 0,
        "source_target_arrays_read": 0 if unlabeled else 2,
        "training_targets": "authorized_endpoints_only",
        "physics_targets_constructed": False,
    })
    if method == "physics_anchor":
        pools["anchor"], manifest["physical_anchor"] = build_physics_anchor_view(pools["physics"])
    return pools, manifest
