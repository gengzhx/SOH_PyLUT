"""同构量化 LUT 模型的 GPU 显存向量化批量后校准运行器。

严格复用现有数据集视图、量化原语、物理残差与学习率公式，
将多组同拓扑（相同 M/R 活动图与数据步数）任务沿批首维 K 堆叠训练，
消除多进程 WDDM 上下文切换与小核发射开销，同时按原目录/checkpoint 契约落盘。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from datetime import UTC, datetime
import math
from pathlib import Path
from typing import Any
from uuid import uuid4

import torch
from torch import Tensor, nn
from tqdm.auto import tqdm

from soh_pylut.compression.artifacts import load_model_asset
from soh_pylut.data.postcalibration import CalibrationBatches
from soh_pylut.data.views import read_calibration_view
from soh_pylut.experiments.matrix import (
    collect_matrix_records,
    expand_matrix_jobs,
    save_matrix_result,
)
from soh_pylut.experiments.results import (
    collect_experiment_result,
    create_job_records,
    save_experiment_result,
)
from soh_pylut.modeling.layers.active_edges import ActiveEdgeGraph
from soh_pylut.modeling.layers.quantization import (
    INT32_MAX,
    INT32_MIN,
    quantized_bounds,
    quantized_interpolation,
    round_half_away_from_zero,
    ste_replace,
)
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.runtime.context import RepositoryContext, prepare_run
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.runtime.results import (
    CheckpointSelection,
    collect_training_result,
    save_training_result,
)
from soh_pylut.tasks.schedulers import build_postcalibration_lr
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import now_iso, read_yaml, write_yaml


class BatchedLUTLayer(nn.Module):
    """沿模型维 K 堆叠的同构量化 LUT 层；支持同桶多分辨率填充并对每个切片等价。"""

    def __init__(
        self,
        template_graph: ActiveEdgeGraph,
        lower: Tensor,
        upper: Tensor,
        resolutions: Sequence[int],
        q_latent: Tensor,
        scale: Tensor,
        q_min: Tensor,
        q_max: Tensor,
    ) -> None:
        super().__init__()
        self.in_features = template_graph.in_features
        self.out_features = template_graph.out_features
        self.num_edges = len(template_graph.edges)
        self.q_latent = nn.Parameter(q_latent.contiguous())
        self.register_buffer("scale", scale.contiguous())
        self.register_buffer("lower", lower.contiguous())
        self.register_buffer("upper", upper.contiguous())
        self.register_buffer("q_min", q_min.contiguous())
        self.register_buffer("q_max", q_max.contiguous())

        src_long = template_graph._src_long.detach().clone()
        self.register_buffer("_src_long", src_long)
        self.register_buffer("_src_selector", template_graph._src_selector.detach().clone())
        lo_edges = self.lower[src_long].view(1, 1, -1)
        hi_edges = self.upper[src_long].view(1, 1, -1)
        self.register_buffer("lo_edges", lo_edges)
        self.register_buffer("hi_edges", hi_edges)
        self.register_buffer("span_edges", hi_edges - lo_edges)
        res_t = torch.tensor(list(resolutions), dtype=torch.float32).view(-1, 1, 1)
        self.register_buffer("res_max_m1", res_t - 1.0)
        self.register_buffer("left_max", (res_t - 2.0).to(torch.long))
        k_size, n_edges, res_pad = self.q_latent.shape
        self.register_buffer(
            "_base_idx",
            (torch.arange(k_size * n_edges, dtype=torch.long) * res_pad).view(k_size, 1, n_edges),
        )

        self._uniform_degree = template_graph._uniform_degree
        if self._uniform_degree is None:
            self._max_degree = template_graph._max_degree
            self.register_buffer("_gather_idx", template_graph._gather_idx.detach().clone())
            dst_sel = torch.zeros((n_edges, self.out_features), dtype=torch.float32)
            if n_edges > 0:
                dst_sel[torch.arange(n_edges, dtype=torch.long), template_graph._dst_long.cpu()] = 1.0
            self.register_buffer("_dst_selector", dst_sel)
        else:
            self._max_degree = self._uniform_degree
            self.register_buffer("_gather_idx", None)
            self.register_buffer("_dst_selector", None)

    def compact(self, keep: Tensor) -> None:
        """收缩仍未早停的活跃模型切片。"""
        self.q_latent = nn.Parameter(self.q_latent.detach()[keep].contiguous())
        self.scale = self.scale[keep].contiguous()
        self.q_min = self.q_min[keep].contiguous()
        self.q_max = self.q_max[keep].contiguous()
        self.res_max_m1 = self.res_max_m1[keep].contiguous()
        self.left_max = self.left_max[keep].contiguous()
        self._base_idx = self._base_idx[: self.q_latent.shape[0]]

    def forward(self, value: Tensor) -> Tensor:
        """[K, B, I] -> [K, B, O]，保持与 LUTLayer.forward 完全一致的边界与溢出检查。"""
        if not bool(torch.isfinite(value).all()):
            raise ValueError("LUT input contains a nonfinite value")
        k_size, batch_size, _ = value.shape
        if value.is_cuda and value.dtype == torch.float32:
            edge_input = value @ self._src_selector
        else:
            edge_input = value[:, :, self._src_long]
        clipped = ste_replace(
            edge_input,
            torch.maximum(torch.minimum(edge_input, self.hi_edges), self.lo_edges),
        )
        position = torch.minimum(
            torch.clamp_min(((clipped - self.lo_edges) / self.span_edges) * self.res_max_m1, 0.0),
            self.res_max_m1,
        )
        left = torch.minimum(torch.floor(position).long().clamp_min(0), self.left_max)
        fraction = position - left.to(position.dtype)

        rounded = round_half_away_from_zero(self.q_latent)
        codes = ste_replace(
            self.q_latent,
            torch.maximum(torch.minimum(rounded, self.q_max), self.q_min),
        )
        # 1D index_select avoids torch.gather backward's [K, B, A, R] zero buffer, making LUT lookup O(1) in R.
        flat_codes = codes.reshape(-1)
        flat_left = (self._base_idx[:k_size] + left).reshape(-1)
        left_vals = flat_codes.index_select(0, flat_left).view(k_size, batch_size, self.num_edges)
        right_vals = flat_codes.index_select(0, flat_left + 1).view(k_size, batch_size, self.num_edges)
        edges = quantized_interpolation(left_vals, right_vals, fraction)

        if self._uniform_degree is not None:
            accumulated = edges.reshape(k_size, batch_size, self.out_features, self._uniform_degree).sum(dim=3)
        elif self._max_degree == 0:
            accumulated = edges.new_zeros((k_size, batch_size, self.out_features))
        elif edges.is_cuda and edges.dtype == torch.float32 and self._dst_selector is not None:
            accumulated = edges @ self._dst_selector
        else:
            padded = torch.cat((edges, edges.new_zeros((k_size, batch_size, 1))), dim=2)
            accumulated = (
                padded[:, :, self._gather_idx]
                .reshape(k_size, batch_size, self.out_features, self._max_degree)
                .sum(dim=3)
            )
        output = accumulated * self.scale[:, None, :]
        has_error = bool(
            (((accumulated < INT32_MIN) | (accumulated > INT32_MAX)).any() | (~torch.isfinite(output)).any()).item()
        )
        if has_error:
            raise ArithmeticError("quantized hard forward overflowed or produced a nonfinite value")
        return output


class BatchedLUTKAN(nn.Module):
    """多层堆叠量化 LUTKAN，支持按桶填充不同 resolution。"""

    def __init__(self, models: Sequence[LUTKAN]) -> None:
        super().__init__()
        first = models[0]
        self.resolutions = [int(m.resolution) for m in models]
        max_r = max(self.resolutions)
        layers: list[BatchedLUTLayer] = []
        for idx, tmpl in enumerate(first.layers):
            num_edges = len(tmpl.graph.edges)
            q_latent = torch.zeros((len(models), num_edges, max_r), dtype=torch.float32)
            for k, m in enumerate(models):
                r = self.resolutions[k]
                q_latent[k, :, :r] = m.layers[idx].q_latent.detach()
            scale = torch.stack([m.layers[idx].scale.detach() for m in models], dim=0)
            bounds = [quantized_bounds(m.bitwidth) for m in models]
            q_min = torch.tensor([b[0] for b in bounds], dtype=torch.float32).view(-1, 1, 1)
            q_max = torch.tensor([b[1] for b in bounds], dtype=torch.float32).view(-1, 1, 1)
            layers.append(
                BatchedLUTLayer(
                    tmpl.graph,
                    tmpl.lower.detach(),
                    tmpl.upper.detach(),
                    self.resolutions,
                    q_latent,
                    scale,
                    q_min,
                    q_max,
                )
            )
        self.layers = nn.ModuleList(layers)

    def compact(self, keep: Tensor) -> None:
        for layer in self.layers:
            layer.compact(keep)

    def forward(self, value: Tensor) -> Tensor:
        for layer in self.layers:
            value = layer(value)
        return value


def _resolution_bucket(resolution: int) -> str:
    if resolution <= 16:
        return "r16"
    if resolution <= 64:
        return "r64"
    return f"r{resolution}"


def _topology_key(asset_payload: Mapping[str, Any]) -> tuple[Any, ...]:
    meta = asset_payload["solution_meta"]
    return (
        meta["kind"],
        tuple(meta["widths"]),
        tuple(tuple(e) for e in meta["active_edges"]),
        _resolution_bucket(int(meta["resolution"])),
        tuple(tuple(row) for row in meta["lower"]),
        tuple(tuple(row) for row in meta["upper"]),
        repr(asset_payload["container_cfg"]),
    )


def _schedule_lrs(
    total_epochs: int,
    warmup_epochs: int,
    warmup_lr: float,
    final_lr: float,
    peak_lr: float,
) -> list[float]:
    dummy_param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([dummy_param], lr=peak_lr)
    sched = build_postcalibration_lr(
        opt,
        total_epochs=total_epochs,
        warmup_epochs=warmup_epochs,
        warmup_lr=warmup_lr,
        final_lr=final_lr,
    )
    lrs: list[float] = []
    for _ in range(total_epochs):
        lrs.append(float(opt.param_groups[0]["lr"]))
        opt.step()
        sched.step()
    return lrs


def _build_train_batches(
    datasets: Sequence[CalibrationBatches],
    stream_keys: Sequence[tuple[Any, ...]],
    epoch: int,
) -> list[dict[str, dict[str, Tensor]]]:
    """按 [steps][pool][field] 组装 [K, N, ...] GPU 训练批；同源数据流去重后只索引一次。"""
    unique_idx_by_key: dict[tuple[Any, ...], int] = {}
    unique_ds: list[CalibrationBatches] = []
    stream_map: list[int] = []
    for ds, skey in zip(datasets, stream_keys):
        if skey not in unique_idx_by_key:
            unique_idx_by_key[skey] = len(unique_ds)
            ds.set_epoch(epoch)
            unique_ds.append(ds)
        stream_map.append(unique_idx_by_key[skey])

    steps = len(unique_ds[0])
    bs = unique_ds[0].batch_size
    pool_names = tuple(unique_ds[0].orders.keys())
    has_anchors = unique_ds[0].anchors is not None
    device = next(iter(unique_ds[0].pools[pool_names[0]].values())).device
    per_ds_orders = [
        {name: ord_tensor.to(device) for name, ord_tensor in ds.orders.items()}
        for ds in unique_ds
    ]
    per_ds_counts = [{name: len(ord_d[name]) for name in pool_names} for ord_d in per_ds_orders]
    aranges = {
        c: torch.arange(min(bs, c), device=device)
        for c in {c for d in per_ds_counts for c in d.values()}
    }
    selector_t = torch.tensor(stream_map, device=device, dtype=torch.long)

    anchors_batched = (
        {"x1": torch.stack([ds.anchors["x1"] for ds in unique_ds], dim=0)[selector_t]}
        if has_anchors
        else None
    )

    stacked_steps: list[dict[str, dict[str, Tensor]]] = []
    for step in range(steps):
        step_dict: dict[str, dict[str, Tensor]] = {}
        for name in pool_names:
            fields = tuple(unique_ds[0].pools[name].keys())
            per_u_fields: dict[str, list[Tensor]] = {f: [] for f in fields}
            for u_idx, ds in enumerate(unique_ds):
                cnt = per_ds_counts[u_idx][name]
                start = (step * bs) % cnt
                idx = per_ds_orders[u_idx][name][(aranges[cnt] + start) % cnt]
                pool = ds.pools[name]
                for f in fields:
                    per_u_fields[f].append(pool[f][idx])
            step_dict[name] = {
                f: torch.stack(lst, dim=0)[selector_t] for f, lst in per_u_fields.items()
            }
        if anchors_batched is not None:
            step_dict["anchor"] = anchors_batched
        stacked_steps.append(step_dict)
    return stacked_steps


def _build_val_batches(
    datasets: Sequence[CalibrationBatches],
) -> list[dict[str, dict[str, Tensor]]]:
    steps = len(datasets[0])
    bs = datasets[0].batch_size
    pool_names = tuple(datasets[0].orders.keys())
    device = next(iter(datasets[0].pools[pool_names[0]].values())).device
    val_orders = [
        {name: ord_tensor.to(device) for name, ord_tensor in ds.orders.items()}
        for ds in datasets
    ]
    has_anchors = datasets[0].anchors is not None
    anchors_batched = (
        {"x1": torch.stack([ds.anchors["x1"] for ds in datasets], dim=0)}
        if has_anchors
        else None
    )
    out: list[dict[str, dict[str, Tensor]]] = []
    for step in range(steps):
        step_dict: dict[str, dict[str, Tensor]] = {}
        for name in pool_names:
            first_slice = val_orders[0][name][step * bs : (step + 1) * bs]
            if not len(first_slice):
                continue
            fields = tuple(datasets[0].pools[name].keys())
            per_k_fields: dict[str, list[Tensor]] = {f: [] for f in fields}
            for k_idx, ds in enumerate(datasets):
                idx = val_orders[k_idx][name][step * bs : (step + 1) * bs]
                pool = ds.pools[name]
                for f in fields:
                    per_k_fields[f].append(pool[f][idx])
            step_dict[name] = {f: torch.stack(lst, dim=0) for f, lst in per_k_fields.items()}
        if anchors_batched is not None and step == 0:
            step_dict["anchor"] = anchors_batched
        out.append(step_dict)
    return out


def _physics_outputs_batched(
    solution: BatchedLUTKAN,
    dynamics: nn.Module,
    features: Tensor,
    *,
    create_graph: bool,
) -> dict[str, Tensor]:
    k_size, batch_size, feat_dim = features.shape
    with torch.enable_grad():
        inputs = features.detach().clone().requires_grad_(True)
        u = solution(inputs)
        grad = torch.autograd.grad(u.sum(), inputs, create_graph=create_graph)[0]
        u_x, u_t = grad[:, :, :-1], grad[:, :, -1:]
        dyn_in = torch.cat((inputs, u, u_x), dim=-1).reshape(k_size * batch_size, -1)
        dyn = dynamics(dyn_in).reshape(k_size, batch_size, 1)
        return {"u": u, "u_x": u_x, "u_t": u_t, "F": dyn}


def _persist_completed_job(
    *,
    spec: dict[str, Any],
    best_q: list[Tensor],
    last_q: list[Tensor],
    best_score: float,
    best_epoch: int,
    last_epoch: int,
    global_step: int,
    fit_metrics: dict[str, float],
    template_cpu_state: dict[str, Tensor],
    repository: RepositoryContext,
    job_dir: Path,
    artifact_exporter: Callable[[dict[str, Any], dict[str, Any], Path], str | Path | None] | None,
) -> None:
    job_cfg = spec["cfg"]
    run_ctx = prepare_run(job_cfg, repository)
    write_yaml(run_ctx.path / "config.yaml", job_cfg)
    ckpt_dir = run_ctx.path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_sd = {f"model.{k}": v.clone() for k, v in template_cpu_state.items()}
    last_sd = {f"model.{k}": v.clone() for k, v in template_cpu_state.items()}
    for layer_idx, (bq, lq) in enumerate(zip(best_q, last_q)):
        best_sd[f"model.solution_u.layers.{layer_idx}.q_latent"] = bq
        last_sd[f"model.solution_u.layers.{layer_idx}.q_latent"] = lq

    best_path = ckpt_dir / "best.ckpt"
    last_path = ckpt_dir / "last.ckpt"
    torch.save({"state_dict": best_sd, "epoch": best_epoch, "global_step": global_step}, best_path)
    torch.save({"state_dict": last_sd, "epoch": last_epoch, "global_step": global_step}, last_path)

    selection = CheckpointSelection(
        monitor=job_cfg["callbacks"]["model_checkpoint"]["monitor"],
        mode=job_cfg["callbacks"]["model_checkpoint"]["mode"],
        best_score=float(best_score),
        best_checkpoint=str(best_path),
        last_checkpoint=str(last_path),
    )
    train_result = collect_training_result(
        run=run_ctx,
        fit_metrics=fit_metrics,
        test_metrics=(),
        selection=selection,
        mlflow_run_id=None,
    )
    save_training_result(train_result, run_ctx)

    job = spec["job"]
    job["status"] = "success"
    job["run_dir"] = str(run_ctx.path)
    job["finished_at"] = now_iso()
    job["result"] = train_result
    job["error"] = None
    if artifact_exporter is not None:
        artifact_exporter(job, spec["params"], job_dir)


def _run_batched_group(
    group_specs: list[dict[str, Any]],
    *,
    repository: RepositoryContext,
    output_dir: Path,
    artifact_exporter: Callable[[dict[str, Any], dict[str, Any], Path], str | Path | None] | None,
    device: torch.device,
    view_cache: dict[tuple[Any, ...], dict[str, dict[str, Tensor]]],
    dynamics_cache: dict[str, nn.Module],
    on_job_done: Callable[[], None] | None = None,
) -> None:
    k_total = len(group_specs)
    models_cpu = [load_model_asset(spec["asset_path"], device="cpu") for spec in group_specs]
    template_cpu_states = [
        {name: val.detach().cpu() for name, val in m.state_dict().items()}
        for m in models_cpu
    ]
    first_cfg = group_specs[0]["cfg"]
    max_epochs = int(first_cfg["trainer"]["max_epochs"])
    dyn_key = repr(models_cpu[0]._container_cfg if hasattr(models_cpu[0], "_container_cfg") else group_specs[0]["asset_path"])
    if dyn_key not in dynamics_cache:
        dyn = models_cpu[0].dynamical_F.to(device)
        dyn.requires_grad_(False)
        dyn.eval()
        dynamics_cache[dyn_key] = dyn
    dynamics = dynamics_cache[dyn_key]

    batched_sol = BatchedLUTKAN([m.solution_u for m in models_cpu]).to(device)
    model_resolutions = batched_sol.resolutions

    method = first_cfg["task"]["method"]
    alpha = float(first_cfg["task"]["alpha"])
    beta = float(first_cfg["task"]["beta"])
    anchor_soh = float(first_cfg["task"]["anchor_soh"])
    anchor_weight = float(first_cfg["task"]["anchor_weight"])
    physics_scale = float(first_cfg["task"]["physics_scale"])
    grad_clip = float(first_cfg["trainer"]["gradient_clip_val"])
    patience = int(first_cfg["callbacks"]["early_stopping"]["patience"])
    min_delta = float(first_cfg["callbacks"]["early_stopping"]["min_delta"])
    peak_lr = float(first_cfg["task"]["optimizer"]["lr"])
    sched_cfg = first_cfg["task"]["lr_schedule"]["scheduler"]
    lrs = _schedule_lrs(
        total_epochs=int(sched_cfg["total_epochs"]),
        warmup_epochs=int(sched_cfg["warmup_epochs"]),
        warmup_lr=float(sched_cfg["warmup_lr"]),
        final_lr=float(sched_cfg["final_lr"]),
        peak_lr=peak_lr,
    )

    train_datasets: list[CalibrationBatches] = []
    train_stream_keys: list[tuple[Any, ...]] = []
    val_datasets: list[CalibrationBatches] = []
    train_bs = int(first_cfg["data"]["dataloader"]["train"]["batch_size"])
    val_bs = int(first_cfg["data"]["dataloader"]["val"]["batch_size"])

    for spec in group_specs:
        dc = spec["cfg"]["data"]
        root = resolve_path(repository.root, dc["dataset_root"])
        for role, frac, cnt, shuf in (
            ("train", float(dc["label_fraction"]), dc["train_battery_count"], bool(dc["shuffle_physics"])),
            ("val", 1.0, None, bool(dc["shuffle_physics"])),
        ):
            key = (str(root), role, frac, cnt, int(dc["seed"]), shuf)
            if key not in view_cache:
                pools_cpu = read_calibration_view(
                    root,
                    role,
                    label_fraction=frac,
                    train_battery_count=cnt,
                    seed=int(dc["seed"]),
                    shuffle_physics=shuf,
                )
                view_cache[key] = {
                    pname: {fname: tensor.to(device) for fname, tensor in pdict.items()}
                    for pname, pdict in pools_cpu.items()
                }
        tkey = (str(root), "train", float(dc["label_fraction"]), dc["train_battery_count"], int(dc["seed"]), bool(dc["shuffle_physics"]))
        vkey = (str(root), "val", 1.0, None, int(dc["seed"]), bool(dc["shuffle_physics"]))
        train_pools = view_cache[tkey]
        val_pools = view_cache[vkey]
        if method == "data_only":
            train_pools = {"data": train_pools["data"]}
            val_pools = {"data": val_pools["data"]}
        elif method == "data_raw_physics":
            train_pools = {"data": train_pools["data"], "raw_physics": train_pools["raw_physics"]}
            val_pools = {"data": val_pools["data"], "raw_physics": val_pools["raw_physics"]}
        elif method == "physics_only":
            train_pools = {"physics": train_pools["physics"], "anchor": train_pools["anchor"]}
            val_pools = {"physics": val_pools["physics"], "anchor": val_pools["anchor"]}
        else:
            train_pools = {"data": train_pools["data"], "physics": train_pools["physics"]}
            val_pools = {"data": val_pools["data"], "physics": val_pools["physics"]}
        train_datasets.append(CalibrationBatches(train_pools, train_bs, training=True, seed=int(dc["seed"])))
        train_stream_keys.append(tkey)
        val_datasets.append(CalibrationBatches(val_pools, val_bs, training=False, seed=int(dc["seed"])))

    # 预构建全部共享 val batches
    val_steps_all = _build_val_batches(val_datasets)

    # Adam 状态 [K_active, A, R]
    exp_avg = [torch.zeros_like(l.q_latent.data) for l in batched_sol.layers]
    exp_avg_sq = [torch.zeros_like(l.q_latent.data) for l in batched_sol.layers]
    adam_step = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    active_orig_idx = list(range(k_total))
    best_scores = [float("inf")] * k_total
    best_epochs = [0] * k_total
    wait_counts = [0] * k_total
    best_states: list[list[Tensor] | None] = [None] * k_total
    best_metrics: list[dict[str, float]] = [{} for _ in range(k_total)]

    for epoch in range(max_epochs):
        if not active_orig_idx:
            break
        lr = lrs[min(epoch, len(lrs) - 1)]
        active_train_ds = [train_datasets[i] for i in active_orig_idx]
        active_stream_keys = [train_stream_keys[i] for i in active_orig_idx]
        train_steps = _build_train_batches(active_train_ds, active_stream_keys, epoch)

        for batch in train_steps:
            k_cur = len(active_orig_idx)
            zero = torch.zeros(k_cur, device=device, dtype=torch.float32)
            data_loss = physics_loss = monotonic_loss = anchor_loss = zero

            if method in ("data_only", "data_physics", "data_raw_physics"):
                db = batch["data"]
                cnt_d = db["y1"].shape[1]
                pred = batched_sol(torch.cat((db["x1"], db["x2"]), dim=1))
                pred1, pred2 = pred[:, :cnt_d], pred[:, cnt_d:]
                err1 = (pred1 - db["y1"]).square()
                err2 = (pred2 - db["y2"]).square()
                data_loss = 0.5 * (err1.mean(dim=(1, 2)) + err2.mean(dim=(1, 2)))
                monotonic_loss = torch.relu((pred2 - pred1) * (db["y1"] - db["y2"])).sum(dim=(1, 2))

            if method == "data_raw_physics":
                rb = batch["raw_physics"]
                cnt_r = rb["x1"].shape[1]
                pred_r = batched_sol(torch.cat((rb["x1"], rb["x2"]), dim=1))
                pred_slope = (pred_r[:, cnt_r:] - pred_r[:, :cnt_r]) / rb["dt"]
                physics_loss = (pred_slope - rb["target_slope"]).square().mean(dim=(1, 2))

            if method in ("data_physics", "physics_only"):
                pb = batch["physics"]
                cnt_p = pb["x1"].shape[1]
                feats = torch.cat((pb["x1"], pb["x2"]), dim=1)
                if "x1_target" in pb:
                    with torch.enable_grad():
                        inp = feats.detach().clone().requires_grad_(True)
                        u = batched_sol(inp)
                        u_t = torch.autograd.grad(u.sum(), inp, create_graph=True)[0][:, :, -1:]
                    t_feats = torch.cat((pb["x1_target"], pb["x2_target"]), dim=1)
                    t_rate = _physics_outputs_batched(batched_sol, dynamics, t_feats, create_graph=False)["F"].detach()
                    residual = u_t - physics_scale * t_rate
                else:
                    out = _physics_outputs_batched(batched_sol, dynamics, feats, create_graph=True)
                    residual = out["u_t"] - physics_scale * out["F"]
                physics_loss = 0.5 * (
                    residual[:, :cnt_p].square().mean(dim=(1, 2))
                    + residual[:, cnt_p:].square().mean(dim=(1, 2))
                )

            if method == "physics_only":
                ab = batch["anchor"]
                anchor_loss = (batched_sol(ab["x1"]) - anchor_soh).square().mean(dim=(1, 2))

            if method == "physics_only":
                total = physics_loss + anchor_weight * anchor_loss
            elif method == "data_only":
                total = data_loss
            else:
                total = data_loss + alpha * physics_loss + beta * monotonic_loss

            if not bool(torch.isfinite(total).all()):
                raise FloatingPointError("batched postcalibration training loss is nonfinite")

            for layer in batched_sol.layers:
                if layer.q_latent.grad is not None:
                    layer.q_latent.grad.zero_()
            total.sum().backward()

            # 逐模型梯度裁剪 + Adam + q_latent 盒约束投影
            grads = [l.q_latent.grad for l in batched_sol.layers]
            sq_norm = torch.zeros(k_cur, device=device, dtype=torch.float32)
            for g in grads:
                if g is not None:
                    sq_norm += g.detach().square().sum(dim=(1, 2))
            clip_coef = (grad_clip / (sq_norm.sqrt() + 1e-6)).clamp_max(1.0).view(k_cur, 1, 1)

            adam_step += 1
            bias1 = 1.0 - beta1**adam_step
            bias2 = 1.0 - beta2**adam_step
            step_size = lr / bias1
            inv_sqrt_bias2 = 1.0 / math.sqrt(bias2)

            with torch.no_grad():
                params_list = [l.q_latent for idx_l, l in enumerate(batched_sol.layers) if grads[idx_l] is not None]
                g_list = [grads[idx_l] * clip_coef for idx_l, l in enumerate(batched_sol.layers) if grads[idx_l] is not None]
                m_list = [exp_avg[idx_l] for idx_l, l in enumerate(batched_sol.layers) if grads[idx_l] is not None]
                v_list = [exp_avg_sq[idx_l] for idx_l, l in enumerate(batched_sol.layers) if grads[idx_l] is not None]
                if params_list:
                    torch._foreach_mul_(m_list, beta1)
                    torch._foreach_add_(m_list, g_list, alpha=1.0 - beta1)
                    torch._foreach_mul_(v_list, beta2)
                    torch._foreach_addcmul_(v_list, g_list, g_list, value=1.0 - beta2)
                    denom_list = torch._foreach_sqrt(v_list)
                    torch._foreach_mul_(denom_list, inv_sqrt_bias2)
                    torch._foreach_add_(denom_list, eps)
                    torch._foreach_addcdiv_(params_list, m_list, denom_list, value=-step_size)
                    for idx_l, layer in enumerate(batched_sol.layers):
                        layer.q_latent.clamp_(layer.q_min, layer.q_max)

        # Validation
        k_cur = len(active_orig_idx)
        active_selector = torch.tensor(active_orig_idx, device=device, dtype=torch.long)
        ep1_sum = torch.zeros(k_cur, device=device, dtype=torch.float32)
        ep2_sum = torch.zeros(k_cur, device=device, dtype=torch.float32)
        phys_sum = torch.zeros(k_cur, device=device, dtype=torch.float32)
        anchor_sum = torch.zeros(k_cur, device=device, dtype=torch.float32)
        ep1_cnt = ep2_cnt = phys_cnt = anchor_cnt = 0

        for vbatch in val_steps_all:
            if method in ("data_only", "data_physics", "data_raw_physics") and "data" in vbatch:
                with torch.no_grad():
                    db = {fn: fv[active_selector] for fn, fv in vbatch["data"].items()}
                    cnt_d = db["y1"].shape[1]
                    pred = batched_sol(torch.cat((db["x1"], db["x2"]), dim=1))
                    pred1, pred2 = pred[:, :cnt_d], pred[:, cnt_d:]
                    ep1_sum += (pred1 - db["y1"]).square().sum(dim=(1, 2))
                    ep2_sum += (pred2 - db["y2"]).square().sum(dim=(1, 2))
                    ep1_cnt += cnt_d
                    ep2_cnt += cnt_d
            if method == "data_raw_physics" and "raw_physics" in vbatch:
                with torch.no_grad():
                    rb = {fn: fv[active_selector] for fn, fv in vbatch["raw_physics"].items()}
                    cnt_r = rb["x1"].shape[1]
                    pred_r = batched_sol(torch.cat((rb["x1"], rb["x2"]), dim=1))
                    pred_slope = (pred_r[:, cnt_r:] - pred_r[:, :cnt_r]) / rb["dt"]
                    batch_phys = (pred_slope - rb["target_slope"]).square().mean(dim=(1, 2))
                    phys_sum += batch_phys * cnt_r
                    phys_cnt += cnt_r
            if method in ("data_physics", "physics_only") and "physics" in vbatch:
                pb = {fn: fv[active_selector] for fn, fv in vbatch["physics"].items()}
                cnt_p = pb["x1"].shape[1]
                feats = torch.cat((pb["x1"], pb["x2"]), dim=1)
                if "x1_target" in pb:
                    with torch.enable_grad():
                        inp = feats.detach().clone().requires_grad_(True)
                        u = batched_sol(inp)
                        u_t = torch.autograd.grad(u.sum(), inp, create_graph=False)[0][:, :, -1:]
                    t_feats = torch.cat((pb["x1_target"], pb["x2_target"]), dim=1)
                    with torch.no_grad():
                        t_rate = _physics_outputs_batched(batched_sol, dynamics, t_feats, create_graph=False)["F"]
                    residual = (u_t - physics_scale * t_rate).detach()
                else:
                    out = _physics_outputs_batched(batched_sol, dynamics, feats, create_graph=False)
                    residual = (out["u_t"] - physics_scale * out["F"]).detach()
                batch_phys = 0.5 * (
                    residual[:, :cnt_p].square().mean(dim=(1, 2))
                    + residual[:, cnt_p:].square().mean(dim=(1, 2))
                )
                phys_sum += batch_phys * cnt_p
                phys_cnt += cnt_p
            if method == "physics_only" and "anchor" in vbatch:
                with torch.no_grad():
                    ab = {fn: fv[active_selector] for fn, fv in vbatch["anchor"].items()}
                    cnt_a = ab["x1"].shape[1]
                    loss_a = (batched_sol(ab["x1"]) - anchor_soh).square().mean(dim=(1, 2))
                    anchor_sum += loss_a * cnt_a
                    anchor_cnt += cnt_a

        val_ep1 = ep1_sum / ep1_cnt if ep1_cnt else torch.zeros(k_cur, device=device)
        val_ep2 = ep2_sum / ep2_cnt if ep2_cnt else torch.zeros(k_cur, device=device)
        val_data = 0.5 * (val_ep1 + val_ep2) if ep1_cnt else torch.zeros(k_cur, device=device)
        val_phys = phys_sum / phys_cnt if phys_cnt else torch.zeros(k_cur, device=device)
        val_anch = anchor_sum / anchor_cnt if anchor_cnt else torch.zeros(k_cur, device=device)

        if method == "physics_only":
            val_obj = val_phys + anchor_weight * val_anch
        elif method == "data_only":
            val_obj = val_data
        else:
            val_obj = val_data + alpha * val_phys

        if not bool(torch.isfinite(val_obj).all()):
            raise FloatingPointError("batched postcalibration validation objective is nonfinite")

        val_obj_cpu = val_obj.detach().cpu().tolist()
        val_data_cpu = val_data.detach().cpu().tolist()
        val_phys_cpu = val_phys.detach().cpu().tolist()
        val_anch_cpu = val_anch.detach().cpu().tolist()
        val_ep1_cpu = val_ep1.detach().cpu().tolist()
        val_ep2_cpu = val_ep2.detach().cpu().tolist()

        keep_local: list[int] = []
        steps_per_epoch = len(train_steps)
        global_step = (epoch + 1) * steps_per_epoch

        for loc_idx, orig_idx in enumerate(active_orig_idx):
            score = float(val_obj_cpu[loc_idx])
            if score < best_scores[orig_idx] - min_delta:
                best_scores[orig_idx] = score
                best_epochs[orig_idx] = epoch
                wait_counts[orig_idx] = 0
                res_k = model_resolutions[orig_idx]
                best_states[orig_idx] = [
                    l.q_latent.detach()[loc_idx, :, :res_k].cpu().clone() for l in batched_sol.layers
                ]
                m_dict: dict[str, float] = {"val_objective": score}
                if ep1_cnt:
                    m_dict["val_endpoint1_loss"] = float(val_ep1_cpu[loc_idx])
                    m_dict["val_endpoint2_loss"] = float(val_ep2_cpu[loc_idx])
                    m_dict["val_data_loss"] = float(val_data_cpu[loc_idx])
                    m_dict["val/y/mse"] = float(val_ep1_cpu[loc_idx])
                if phys_cnt:
                    m_dict["val_physics_loss"] = float(val_phys_cpu[loc_idx])
                if anchor_cnt:
                    m_dict["val_anchor_loss"] = float(val_anch_cpu[loc_idx])
                best_metrics[orig_idx] = m_dict
            else:
                wait_counts[orig_idx] += 1

            finished = (wait_counts[orig_idx] >= patience) or (epoch == max_epochs - 1)
            if finished:
                res_k = model_resolutions[orig_idx]
                last_q = [l.q_latent.detach()[loc_idx, :, :res_k].cpu().clone() for l in batched_sol.layers]
                bq = best_states[orig_idx] if best_states[orig_idx] is not None else last_q
                _persist_completed_job(
                    spec=group_specs[orig_idx],
                    best_q=bq,
                    last_q=last_q,
                    best_score=best_scores[orig_idx],
                    best_epoch=best_epochs[orig_idx],
                    last_epoch=epoch,
                    global_step=global_step,
                    fit_metrics=best_metrics[orig_idx],
                    template_cpu_state=template_cpu_states[orig_idx],
                    repository=repository,
                    job_dir=output_dir / "jobs" / f"{group_specs[orig_idx]['job']['index']:03d}",
                    artifact_exporter=artifact_exporter,
                )
                if on_job_done is not None:
                    on_job_done()
            else:
                keep_local.append(loc_idx)

        if len(keep_local) < len(active_orig_idx):
            if not keep_local:
                active_orig_idx = []
                break
            keep_t = torch.tensor(keep_local, device=device, dtype=torch.long)
            batched_sol.compact(keep_t)
            exp_avg = [t[keep_t].contiguous() for t in exp_avg]
            exp_avg_sq = [t[keep_t].contiguous() for t in exp_avg_sq]
            active_orig_idx = [active_orig_idx[i] for i in keep_local]


def run_batched_postcalibration_jobs(
    *,
    jobs: list[dict[str, Any]],
    param_records: list[dict[str, Any]],
    matrix_name: str,
    output_dir: Path,
    started_at: str,
    repository: RepositoryContext,
    artifact_exporter: Callable[[dict[str, Any], dict[str, Any], Path], str | Path | None] | None,
    batch_device: str = "cuda",
) -> list[dict[str, Any]]:
    """对可向量化的量化 LUT 后校准任务分组并在 GPU 上批量训练；不兼容项返回给常规 runner。"""
    device = torch.device(batch_device)
    pending_indices = [i for i, j in enumerate(jobs) if j["status"] != "success"]
    if not pending_indices:
        return []

    asset_meta_cache: dict[str, Mapping[str, Any]] = {}
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    fallback_jobs: list[dict[str, Any]] = []

    for idx in pending_indices:
        job = jobs[idx]
        params = param_records[idx]
        if job.get("job_type", "train") != "train":
            fallback_jobs.append(job)
            continue
        cfg = to_plain_dict(compose_config(
            repository.root / "configs",
            config_name=job["config_name"],
            overrides=job["overrides"],
        ))
        if cfg.get("runtime", {}).get("accelerator") == "cpu":
            fallback_jobs.append(job)
            continue
        if cfg["task"].get("_target_") != "soh_pylut.tasks.postcalibration_task.SOHPostCalibrationTask":
            fallback_jobs.append(job)
            continue
        if cfg["model"].get("_target_") != "soh_pylut.compression.artifacts.load_model_asset":
            fallback_jobs.append(job)
            continue
        asset_path = str(resolve_path(repository.root, cfg["model"]["asset_path"]))
        if asset_path not in asset_meta_cache:
            asset_meta_cache[asset_path] = torch.load(asset_path, map_location="cpu", weights_only=False)
        payload = asset_meta_cache[asset_path]
        sol_meta = payload["solution_meta"]
        if sol_meta.get("kind") != "lut" or sol_meta.get("bitwidth") is None:
            fallback_jobs.append(job)
            continue
        if float(cfg["task"]["optimizer"].get("weight_decay", 0.0)) != 0.0:
            fallback_jobs.append(job)
            continue

        # 探测 train/val step 与 batch 长度以保证分组张量完全等长
        dc = cfg["data"]
        root = resolve_path(repository.root, dc["dataset_root"])
        method = cfg["task"]["method"]
        train_bs = int(dc["dataloader"]["train"]["batch_size"])
        val_bs = int(dc["dataloader"]["val"]["batch_size"])
        t_pools = read_calibration_view(
            root, "train",
            label_fraction=float(dc["label_fraction"]),
            train_battery_count=dc["train_battery_count"],
            seed=int(dc["seed"]),
            shuffle_physics=bool(dc["shuffle_physics"]),
        )
        data_n = len(t_pools["data"]["x1"]) if "data" in t_pools and method != "physics_only" else 0
        if method == "data_raw_physics":
            phys_n = len(t_pools["raw_physics"]["x1"]) if "raw_physics" in t_pools else 0
        elif method != "data_only":
            phys_n = len(t_pools["physics"]["x1"])
        else:
            phys_n = 0
        anchor_n = len(t_pools["anchor"]["x1"]) if t_pools.get("anchor") is not None else 0
        train_steps = max(
            math.ceil(data_n / train_bs) if data_n else 0,
            math.ceil(phys_n / train_bs) if phys_n else 0,
        )
        data_step_len = min(train_bs, data_n) if data_n else 0
        phys_step_len = min(train_bs, phys_n) if phys_n else 0

        sched_cfg = cfg["task"]["lr_schedule"]["scheduler"]
        gkey = (
            _topology_key(payload),
            method,
            str(root),
            train_bs,
            val_bs,
            train_steps,
            data_step_len,
            phys_step_len,
            anchor_n,
            bool(dc["shuffle_physics"]),
            float(cfg["task"]["alpha"]),
            float(cfg["task"]["beta"]),
            float(cfg["task"]["anchor_soh"]),
            float(cfg["task"]["anchor_weight"]),
            float(cfg["task"]["physics_scale"]),
            float(cfg["task"]["optimizer"]["lr"]),
            int(sched_cfg["total_epochs"]),
            int(sched_cfg["warmup_epochs"]),
            float(sched_cfg["warmup_lr"]),
            float(sched_cfg["final_lr"]),
            int(cfg["trainer"]["max_epochs"]),
            float(cfg["trainer"]["gradient_clip_val"]),
            int(cfg["callbacks"]["early_stopping"]["patience"]),
            float(cfg["callbacks"]["early_stopping"]["min_delta"]),
        )
        total_edges = len(sol_meta["active_edges"])
        groups[gkey].append({
            "job": job,
            "params": params,
            "cfg": cfg,
            "asset_path": asset_path,
            "total_edges": total_edges,
            "resolution": int(sol_meta["resolution"]),
        })

    view_cache: dict[tuple[Any, ...], dict[str, dict[str, Tensor]]] = {}
    dynamics_cache: dict[str, nn.Module] = {}
    method_order = {"data_only": 0, "data_raw_physics": 1, "data_physics": 2, "physics_only": 3}
    ordered_groups = sorted(
        groups.items(),
        key=lambda kv: (method_order.get(kv[0][1], 9), kv[1][0]["total_edges"], str(kv[0])),
    )
    total_grouped = sum(len(specs) for specs in groups.values())
    with tqdm(total=total_grouped, desc=f"{matrix_name}[gpu-batch]", unit="job") as bar:
        def _checkpoint_progress() -> None:
            snapshot = collect_experiment_result(
                name=matrix_name,
                output_dir=output_dir,
                started_at=started_at,
                finished_at=None,
                status="running",
                jobs=jobs,
                error=None,
            )
            save_experiment_result(snapshot, output_dir)
            bar.update(1)

        for gkey, specs in ordered_groups:
            total_edges = specs[0]["total_edges"]
            method_g = gkey[1]
            # index_select 消除了 [K, B, A, R] 反向缓冲，显存仅随总边数线性缩放（峰值控在 ~7.5 GB 以避开 WDDM 换页）
            cost_factor = 1.0 if method_g == "data_only" else (2.0 if method_g == "data_raw_physics" else 1.5)
            cost_per_model = max(total_edges, 1) * cost_factor
            max_k = max(2, min(36, int(140_000 // cost_per_model)))
            for offset in range(0, len(specs), max_k):
                chunk = specs[offset : offset + max_k]
                for item in chunk:
                    item["job"]["status"] = "running"
                    item["job"]["started_at"] = now_iso()
                _run_batched_group(
                    chunk,
                    repository=repository,
                    output_dir=output_dir,
                    artifact_exporter=artifact_exporter,
                    device=device,
                    view_cache=view_cache,
                    dynamics_cache=dynamics_cache,
                    on_job_done=_checkpoint_progress,
                )
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    return fallback_jobs


def run_postcalibration_matrix(
    cfg: Mapping[str, Any],
    *,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
    artifact_exporter: Callable[[dict[str, Any], dict[str, Any], Path], str | Path | None] | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """兼容 run_matrix 契约：优先在 GPU 上同构向量化批量训练，回退项交给标准 run_experiment。"""
    from soh_pylut.runtime.context import require_repository_root

    repository = context if context is not None else require_repository_root()
    settings = cfg["matrix"] if "matrix" in cfg else cfg
    name = settings["name"]

    if resume_dir is not None:
        output_dir = resolve_path(repository.root, resume_dir)
    else:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        matrix_id = f"{timestamp}-{uuid4().hex[:8]}"
        base_dir = Path(settings.get("output_dir", "runs/matrices"))
        output_dir = resolve_path(repository.root, base_dir / name / matrix_id)

    specs_file = output_dir / "matrix_specs.yaml"
    if resume_dir is not None and specs_file.is_file():
        specs = read_yaml(specs_file)
        jobs_spec = specs["jobs"]
        param_records = specs["param_records"]
        on_error = specs.get("on_error", "raise")
        max_workers = int(specs.get("max_workers", 1))
        cfg_workers = int(settings.get("max_workers", 1))
        if cfg_workers != 1:
            max_workers = cfg_workers
        name = specs.get("name", name)
    else:
        jobs_spec, param_records = expand_matrix_jobs(settings)
        on_error = settings.get("on_error", "raise")
        max_workers = int(settings.get("max_workers", 1))
        output_dir.mkdir(parents=True, exist_ok=resume_dir is not None)
        write_yaml(output_dir / "matrix_config.yaml", deepcopy(dict(settings)))
        write_yaml(specs_file, {
            "name": name,
            "on_error": on_error,
            "max_workers": max_workers,
            "jobs": jobs_spec,
            "param_records": param_records,
        })

    result_file = output_dir / "experiment_result.yaml"
    if result_file.is_file():
        exp_state = read_yaml(result_file)
        jobs = exp_state["jobs"]
        started_at = exp_state.get("started_at") or now_iso()
    else:
        started_at = now_iso()
        jobs = create_job_records(jobs_spec)
        snapshot = collect_experiment_result(
            name=name,
            output_dir=output_dir,
            started_at=started_at,
            finished_at=None,
            status="running",
            jobs=jobs,
            error=None,
        )
        save_experiment_result(snapshot, output_dir)

    fallback_jobs: list[dict[str, Any]] = [j for j in jobs if j["status"] != "success"]
    if torch.cuda.is_available():
        fallback_jobs = run_batched_postcalibration_jobs(
            jobs=jobs,
            param_records=param_records,
            matrix_name=name,
            output_dir=output_dir,
            started_at=started_at,
            repository=repository,
            artifact_exporter=artifact_exporter,
            batch_device="cuda",
        )

    if fallback_jobs:
        experiment_cfg = {
            "experiment": {
                "name": name,
                "output_dir": str(output_dir),
                "on_error": on_error,
                "max_workers": max_workers,
                "jobs": jobs_spec,
            }
        }
        exp_result = run_experiment(
            experiment_cfg,
            context=repository,
            resume_dir=output_dir,
            show_progress=show_progress,
        )
    else:
        exp_result = collect_experiment_result(
            name=name,
            output_dir=output_dir,
            started_at=started_at,
            finished_at=now_iso(),
            status="success",
            jobs=jobs,
            error=None,
        )
        save_experiment_result(exp_result, output_dir)

    artifacts: list[str | Path | None] = []
    for job, params in zip(exp_result["jobs"], param_records):
        if job["status"] == "success" and artifact_exporter is not None:
            job_dir = output_dir / "jobs" / f"{job['index']:03d}"
            artifacts.append(artifact_exporter(job, params, job_dir))
        else:
            result = job.get("result") or {}
            artifacts.append(result.get("asset"))

    records = collect_matrix_records(exp_result, param_records, artifacts=artifacts)
    matrix_result = {
        "schema_version": "matrix-result-v1",
        "status": exp_result["status"],
        "name": name,
        "output_dir": str(output_dir),
        "counts": exp_result["counts"],
        "records": records,
    }
    save_matrix_result(matrix_result, output_dir)
    return matrix_result
