"""R32 语义的剪枝、可选微调、LUT 与量化压缩执行器；微调训练复用 run_train。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import torch

from soh_pylut.compression.artifacts import (
    load_model_asset,
    replace_solution_config,
    save_model_asset,
    state_hash,
)
from soh_pylut.compression.domains import trace_domains
from soh_pylut.compression.lut_builder import build_float_lut
from soh_pylut.compression.pruning import build_nested_masks, edge_importance, rank_edges
from soh_pylut.compression.quantization import quantize_lut
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.evaluation.compression import evaluate_solution
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.runners.components import build_model
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import RepositoryContext, prepare_run, require_repository_root
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import file_hashe, read_yaml, write_csv, write_yaml


def _source_configuration(
    cfg: dict[str, Any], repository: RepositoryContext,
) -> tuple[dict[str, Any], Path]:
    source_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name=cfg["source"]["training_config"],
        overrides=cfg["source"]["overrides"],
    ))
    if cfg["source"]["checkpoint"] is None:
        raise ValueError("source.checkpoint must explicitly name a model checkpoint")
    checkpoint = resolve_under_root(
        repository.root,
        cfg["source"]["checkpoint"],
        allowed_root=RUNS_ROOT,
        field="source.checkpoint",
        allow_absolute=repository.allow_absolute_paths,
    )
    return source_cfg, checkpoint


def validate_compression_config(
    cfg: dict[str, Any], context: RepositoryContext | None = None,
) -> dict[str, Any]:
    """仅校验源配置、checkpoint 及矩阵维度，不创建运行目录。"""
    repository = context if context is not None else require_repository_root()
    _, checkpoint = _source_configuration(cfg, repository)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    settings = cfg["compression"]
    parents = len(settings["retention_percentages"])
    return {
        "source": str(checkpoint),
        "parents": parents,
        "lut_members": parents * len(settings["resolutions"]) * (1 + len(settings["quantization_bits"])),
        "finetune_enabled": cfg["finetune"]["enabled"],
        "evaluation_split": cfg["evaluation"]["split"],
    }


def _bundle(source: torch.nn.Module, solution: torch.nn.Module) -> torch.nn.Module:
    result = deepcopy(source).cpu()
    result.solution_u = solution.cpu()
    result.dynamical_F.requires_grad_(False)
    return result


def _provenance(
    repository: RepositoryContext,
    checkpoint: Path,
    dataset: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository.root,
        capture_output=True,
        text=True,
        check=False,
    )
    paths = [
        *repository.root.glob("src/soh_pylut/compression/*.py"),
        *repository.root.glob("src/soh_pylut/modeling/**/*.py"),
        *repository.root.glob("src/soh_pylut/tasks/*.py"),
        *repository.root.glob("configs/compression/*.yaml"),
        repository.root / "configs/compress.yaml",
        repository.root / "src/soh_pylut/evaluation/compression.py",
        repository.root / "src/soh_pylut/data_build/storage.py",
        repository.root / "src/soh_pylut/runners/compress.py",
        repository.root / "configs/training/soh_pruned_pikan.yaml",
        repository.root / "workflows/compression/run.py",
    ]
    return {
        "source_checkpoint": str(checkpoint),
        "source_checkpoint_sha256": file_hashe(checkpoint),
        "reconstruction_training_config": cfg["source"]["training_config"],
        "original_training_config_verified": False,
        "dataset_root": str(dataset),
        "dataset_manifest_sha256": file_hashe(dataset / "dataset.yaml"),
        "train_npz_sha256": file_hashe(dataset / "train/train.npz"),
        "domain_inputs": "train_x_current_only",
        "reference": "PhyLUT-SOH R32 actual execution semantics",
        "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "implementation_sha256": {
            str(path.relative_to(repository.root)): file_hashe(path)
            for path in paths if path.is_file()
        },
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    }


def _compute_pruning_masks(
    solution_u: torch.nn.Module,
    train: dict[str, torch.Tensor],
    settings: dict[str, Any],
    run_path: Path,
) -> tuple[list[int], dict[float, tuple[tuple[int, int, int], ...]]]:
    scores = edge_importance(solution_u, train, settings["chunk_size"])
    rankings = rank_edges(scores)
    np.savez(run_path / "importance.npz", **{
        f"layer_{index}": score for index, score in enumerate(scores)
    })
    widths = [solution_u.layers[0].in_features] + [
        layer.out_features for layer in solution_u.layers
    ]
    quotas = {float(key): value for key, value in settings["active_edge_quotas"].items()}
    masks = build_nested_masks(widths, rankings, quotas)
    return widths, masks


def _fine_tune(
    cfg: dict[str, Any],
    repository: RepositoryContext,
    asset: Path,
    model_cfg: dict[str, Any],
    dataset: Path,
    output: Path,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    asset_arg = (
        str(asset.relative_to(repository.root))
        if asset.is_relative_to(repository.root)
        else str(asset)
    )
    dataset_arg = (
        str(dataset.relative_to(repository.root))
        if dataset.is_relative_to(repository.root)
        else str(dataset)
    )
    overrides = [
        *cfg["finetune"]["overrides"],
        f"model.manifest_path={json.dumps(asset_arg)}",
        f"data.dataset_root={json.dumps(dataset_arg)}",
        "execution.post_fit_test=false",
        "run.ckpt_path=null",
    ]
    training_cfg = to_plain_dict(compose_config(
        repository.root / "configs",
        config_name=cfg["finetune"]["training_config"],
        overrides=overrides,
    ))
    write_yaml(output / "training_config.yaml", training_cfg)
    result = run_train(training_cfg, context=repository)
    write_yaml(output / "training_result.yaml", result)
    model = initialize_model(
        build_model(model_cfg), result["best_checkpoint"], checkpoint_prefix="model.",
    )
    model.dynamical_F.requires_grad_(False)
    return model, result


def _generate_compressed_assets(
    run_path: Path,
    source: torch.nn.Module,
    source_model_cfg: dict[str, Any],
    widths: list[int],
    masks: dict[float, tuple[tuple[int, int, int], ...]],
    train_x1: torch.Tensor,
    cfg: dict[str, Any],
    repository: RepositoryContext,
    checkpoint: Path,
    dataset: Path,
    provenance: dict[str, Any],
    ddmm_hash: str,
) -> dict[str, Any]:
    settings = cfg["compression"]
    device = settings["device"]
    members: list[dict[str, Any]] = []

    def save_member(
        key: str,
        model: torch.nn.Module,
        model_cfg: dict[str, Any],
        kind: str,
        *,
        retention: float | None = None,
        resolution: int | None = None,
        bitwidth: int | None = None,
        reference: str | None = None,
        parent: str | None = None,
    ) -> Path:
        manifest = save_model_asset(
            run_path / "assets" / key,
            model,
            model_cfg,
            kind=kind,
            provenance={**provenance, "parent_asset": parent},
        )
        members.append({
            "id": key,
            "kind": kind,
            "retention": retention,
            "resolution": resolution,
            "bitwidth": bitwidth,
            "manifest": str(manifest),
            "reference": reference,
        })
        return manifest

    save_member("dense", source, source_model_cfg, "dense")
    for retention in settings["retention_percentages"]:
        edges = masks[float(retention)]
        key = f"M{retention:g}"
        parent_dir = run_path / "parents" / key
        parent_dir.mkdir(parents=True)
        write_yaml(parent_dir / "mask.yaml", {
            "retention": retention,
            "active_edges": [list(edge) for edge in edges],
            "layer_counts": [sum(edge[0] == layer for edge in edges) for layer in range(len(widths) - 1)],
            "importance": "battery_macro_mean_absolute_full_phi",
            "endpoint_deduplication": "battery_index_plus_exact_feature_bytes",
            "canonical_order": "layer_destination_source",
        })
        compact = CompactKAN.from_dense(source.solution_u, edges)
        parent = _bundle(source, compact)
        parent_cfg = replace_solution_config(source_model_cfg, compact)
        parent_key = f"{key}_prefinetune"
        parent_asset = save_member(
            parent_key, parent, parent_cfg, "pruned_prefinetune",
            retention=retention, reference="dense", parent=str(checkpoint),
        )
        if cfg["finetune"]["enabled"] and retention < 100:
            parent, training_result = _fine_tune(
                cfg, repository, parent_asset, parent_cfg, dataset, parent_dir,
            )
            if state_hash(parent.dynamical_F) != ddmm_hash:
                raise ValueError("DDMM changed during compact fine-tuning")
            parent_key = f"{key}_finetuned"
            parent_asset = save_member(
                parent_key, parent, parent_cfg, "pruned_finetuned",
                retention=retention, reference=f"{key}_prefinetune",
                parent=training_result["best_checkpoint"],
            )
        parent = parent.to(device).eval()
        domains = trace_domains(
            parent.solution_u, train_x1, settings["chunk_size"],
            **settings["domain"],
        )
        write_yaml(parent_dir / "domains.yaml", {
            "source": "train_x_current_only",
            "parent_asset": str(parent_asset),
            "layers": [{
                field: getattr(domain, field).tolist()
                for field in ("lower", "upper", "observed_lower", "observed_upper")
            } for domain in domains],
        })
        for resolution in settings["resolutions"]:
            floating = build_float_lut(parent.solution_u, domains, resolution)
            float_key = f"{key}_R{resolution}_Float"
            float_asset = save_member(
                float_key,
                _bundle(source, floating),
                replace_solution_config(source_model_cfg, floating),
                "float_lut",
                retention=retention,
                resolution=resolution,
                reference=parent_key,
                parent=str(parent_asset),
            )
            for bits in settings["quantization_bits"]:
                quantized = quantize_lut(floating, bits)
                save_member(
                    f"{key}_R{resolution}_B{bits}",
                    _bundle(source, quantized),
                    replace_solution_config(source_model_cfg, quantized),
                    "quantized_lut",
                    retention=retention,
                    resolution=resolution,
                    bitwidth=bits,
                    reference=float_key,
                    parent=str(float_asset),
                )

    frozen = {
        "members": [{
            **member,
            "manifest_sha256": file_hashe(member["manifest"]),
            "weights_sha256": read_yaml(member["manifest"])["weights"]["sha256"],
        } for member in members],
        "source_checkpoint_sha256": provenance["source_checkpoint_sha256"],
    }
    write_yaml(run_path / "frozen_models.yaml", frozen)
    return frozen


def _evaluate_members(
    run_path: Path,
    frozen: dict[str, Any],
    dataset: Path,
    cfg: dict[str, Any],
    device: str,
) -> list[dict[str, Any]]:
    evaluation_cfg = cfg["evaluation"]
    split = evaluation_cfg["split"]
    evaluation = {
        key: torch.from_numpy(value[:cfg["limits"]["evaluation_pairs"]])
        for key, value in read_soh_split(dataset, split, ("x1", "y1")).items()
    }
    predictions: dict[str, torch.Tensor] = {}
    rows: list[dict[str, Any]] = []
    for member in frozen["members"]:
        if file_hashe(member["manifest"]) != member["manifest_sha256"]:
            raise ValueError("frozen compression manifest changed before evaluation")
        model, manifest = load_model_asset(member["manifest"], device=device)
        predicted, evaluated = evaluate_solution(
            model.solution_u,
            evaluation["x1"],
            evaluation["y1"],
            batch_size=evaluation_cfg["batch_size"],
            oracle_samples=evaluation_cfg["oracle_samples"],
        )
        predictions[member["id"]] = predicted
        row = {
            **member,
            "split": split,
            "cost": manifest["cost"],
            **evaluated,
        }
        if member["reference"] is not None:
            delta = predicted.double() - predictions[member["reference"]].double()
            row["reference_delta"] = {
                "maximum_absolute_difference": float(delta.abs().max()),
                "rmse": float(delta.square().mean().sqrt()),
            }
        rows.append(row)
        write_yaml(run_path / "evaluation" / f"{member['id']}.yaml", row)
    write_csv(run_path / "summary.csv", [{
        "id": row["id"],
        "split": split,
        "kind": row["kind"],
        "retention": row["retention"],
        "resolution": row["resolution"],
        "bitwidth": row["bitwidth"],
        **row["metrics"],
        "deployment_tensor_bytes": row["cost"].get("deployment_tensor_bytes"),
        "manifest": row["manifest"],
    } for row in rows])
    return rows


def run_compress(
    cfg: dict[str, Any],
    *,
    context: RepositoryContext | None = None,
) -> dict[str, Any]:
    """显式源 checkpoint → 规范 mask → 紧凑父模型 → Float/量化资产 → 冻结后评价。

    不自动搜索历史模型，不使用 Test 选择 M/R/B；finetune 默认关闭，M100 永不微调。
    零训练转换只读取 train 的必要输入；评价 split 在全部成员冻结后才打开。
    """
    repository = context if context is not None else require_repository_root()
    if cfg["run"].get("ckpt_path") is not None:
        raise ValueError("compression creates a new run; use source.checkpoint, not run.ckpt_path")
    source_cfg, checkpoint = _source_configuration(cfg, repository)
    dataset = repository.root / source_cfg["data"]["dataset_root"]
    run = prepare_run(cfg, context=repository)
    write_yaml(run.path / "config.yaml", cfg)
    write_yaml(run.path / "source_config.yaml", source_cfg)
    result: dict[str, Any] = {"status": "running", "run_dir": str(run.path), "members": []}
    write_yaml(run.path / "compression_result.yaml", result)

    original_threads = torch.get_num_threads()
    torch.set_num_threads(cfg["compression"]["num_threads"])
    try:
        settings = cfg["compression"]
        device = settings["device"]
        source = initialize_model(
            build_model(source_cfg["model"]), checkpoint, checkpoint_prefix="model.",
        ).to(device).eval()
        ddmm_hash = state_hash(source.dynamical_F)
        provenance = _provenance(repository, checkpoint, dataset, cfg)
        write_yaml(run.path / "provenance.yaml", provenance)

        train = {
            key: torch.from_numpy(value[:cfg["limits"]["train_pairs"]])
            for key, value in read_soh_split(
                dataset, "train", ("x1", "x2", "battery_index"),
            ).items()
        }
        widths, masks = _compute_pruning_masks(source.solution_u, train, settings, run.path)
        frozen = _generate_compressed_assets(
            run.path,
            source,
            source_cfg["model"],
            widths,
            masks,
            train["x1"],
            cfg,
            repository,
            checkpoint,
            dataset,
            provenance,
            ddmm_hash,
        )
        rows = _evaluate_members(run.path, frozen, dataset, cfg, device)
        split = cfg["evaluation"]["split"]
        result.update({
            "status": "success",
            "member_count": len(rows),
            "members": rows,
            "evaluation_npz_sha256": file_hashe(dataset / split / f"{split}.npz"),
            "finetune_enabled": cfg["finetune"]["enabled"],
            "counts": {
                kind: sum(row["kind"] == kind for row in rows)
                for kind in sorted({row["kind"] for row in rows})
            },
        })
        write_yaml(run.path / "compression_result.yaml", result)
        return result
    except BaseException as error:
        result.update({
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "error": {"type": type(error).__name__, "message": str(error)},
        })
        write_yaml(run.path / "compression_result.yaml", result)
        raise
    finally:
        torch.set_num_threads(original_threads)


run_compression = run_compress
