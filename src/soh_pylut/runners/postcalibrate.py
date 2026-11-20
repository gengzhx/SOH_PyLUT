"""后校准阶段编排：公共训练、资产冻结、阶段内性能与拐点评价。"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import torch

from soh_pylut.compression.artifacts import load_model_asset, save_model_asset, state_hash
from soh_pylut.data.views import METHODS, UNLABELED_METHODS, select_training_batteries
from soh_pylut.data_build.storage import read_soh_split
from soh_pylut.evaluation.postcalibration import evaluate_calibration_assets
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.loading import initialize_model
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.components import build_model
from soh_pylut.runners.compress import run_compress
from soh_pylut.runners.train import run_train
from soh_pylut.runtime.context import RepositoryContext, prepare_run, require_repository_root
from soh_pylut.runtime.paths import RUNS_ROOT, resolve_under_root
from soh_pylut.utils.config import compose_config, to_plain_dict
from soh_pylut.utils.io import file_hashe, read_yaml, write_yaml


def _asset_path(value, repository):
    return resolve_under_root(
        repository.root, value, allowed_root=RUNS_ROOT, field="source.manifest_path",
        allow_absolute=repository.allow_absolute_paths,
    )


def _training_specs(settings):
    for count in dict.fromkeys(settings["train_battery_counts"]):
        selection_seeds = (
            settings["battery_selection_seeds"] if count is not None
            else settings["battery_selection_seeds"][:1]
        )
        # 全部电池或显式编号不依赖选择 seed，不为同一固定集合重复展开训练。
        for selection_seed in dict.fromkeys(selection_seeds):
            for method in settings["methods"]:
                if method == "none":
                    continue
                fractions = (
                    [0.0] if method in UNLABELED_METHODS and 0 in settings["label_fractions"]
                    else [] if method in UNLABELED_METHODS
                    else [value for value in settings["label_fractions"] if value > 0]
                )
                for fraction in dict.fromkeys(fractions):
                    for seed in dict.fromkeys(settings["seeds"]):
                        yield method, float(fraction), seed, count, selection_seed


def _selection_token(settings, count, selection_seed):
    indices = settings["train_battery_indices"]
    if indices is not None:
        digest = hashlib.sha256(json.dumps(sorted(indices)).encode()).hexdigest()[:12]
        return f"I{digest}"
    return f"N{count}_Bseed{selection_seed}" if count is not None else "all"


def validate_postcalibration_config(cfg, context=None):
    """核对明确资产、角色与预算，返回矩阵规模；不创建运行目录或启动训练。"""
    repository = context if context is not None else require_repository_root()
    settings = cfg["calibration"]
    if cfg["run"].get("ckpt_path") is not None:
        raise ValueError("postcalibration creates a new stage run; resume individual dltrain checkpoints")
    if not cfg["sources"]:
        raise ValueError("sources must explicitly list model asset manifests")
    if len({source["id"] for source in cfg["sources"]}) != len(cfg["sources"]):
        raise ValueError("source ids must be unique")
    if any(method not in METHODS for method in settings["methods"]):
        raise ValueError(f"calibration.methods must be drawn from {METHODS}")
    if settings["label_unit"] not in ("battery", "cycle") or any(
        not 0 <= value <= 1 for value in settings["label_fractions"]
    ):
        raise ValueError("use battery/cycle label_unit and label_fractions in [0, 1]")
    if settings["physics_scope"] not in ("selected", "all_train"):
        raise ValueError("physics_scope must be selected or all_train")
    counts = settings["train_battery_counts"]
    if not counts or not settings["battery_selection_seeds"]:
        raise ValueError("train_battery_counts and battery_selection_seeds must not be empty")
    if settings["train_battery_indices"] is not None or any(count is not None for count in counts):
        dataset = repository.root / cfg["data"]["dataset_root"]
        batteries = read_soh_split(dataset, "train", ("battery_index",))["battery_index"]
        for count in counts:
            select_training_batteries(
                batteries, count=count, indices=settings["train_battery_indices"],
                seed=settings["battery_selection_seeds"][0],
            )
    if any(split not in ("val", "test") for split in cfg["evaluation"]["splits"]):
        raise ValueError("evaluation.splits must contain val/test only")
    for source in cfg["sources"]:
        read_yaml(_asset_path(source["manifest_path"], repository))
    return {
        "sources": len(cfg["sources"]),
        "training_jobs_upper_bound": len(cfg["sources"]) * len(list(_training_specs(settings))),
        "uncalibrated_references": len(cfg["sources"]),
        "cascade_enabled": cfg["cascade"]["enabled"],
        "evaluation_splits": cfg["evaluation"]["splits"],
        "train_battery_counts": counts,
        "train_battery_indices": settings["train_battery_indices"],
        "battery_selection_seeds": settings["battery_selection_seeds"],
        "physics_scope": settings["physics_scope"],
    }


def _provenance(repository, dataset, cfg):
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository.root, capture_output=True, text=True,
    )
    package = Path(__file__).resolve().parents[1]
    code_paths = [
        path for directory in ("data", "tasks", "evaluation", "modeling", "compression", "runners")
        for path in (package / directory).rglob("*.py")
    ]
    configs = [
        path for directory in ("training", "postcalibration", "data", "task", "callbacks")
        for path in (repository.root / "configs" / directory).glob("*.yaml")
    ]
    return {
        "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "implementation_sha256": {
            **{f"src/soh_pylut/{path.relative_to(package)}": file_hashe(path) for path in code_paths},
            **{str(path.relative_to(repository.root)): file_hashe(path) for path in configs},
        },
        "dataset_root": str(dataset),
        "dataset_manifest_sha256": file_hashe(dataset / "dataset.yaml"),
        "training_data_sha256": {
            role: file_hashe(dataset / role / f"{role}.npz") for role in ("train", "val")
        },
        "label_budget_scope": "current_calibration_step_not_pretraining_or_upstream_calibration",
        "reference": "PhyLUT-SOH R32 S02 pruning and S04/S06 q-only recovery",
        "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
    }


def _train_asset(
    cfg, repository, asset, manifest, method, fraction, seed, job_dir,
    *, train_battery_count, battery_selection_seed,
):
    source, _ = load_model_asset(asset)
    compact = isinstance(source.solution_u, CompactKAN)
    name = cfg["training"]["compact_config" if compact else "lut_config"]
    overrides = [
        *cfg["training"]["overrides"],
        f"model.manifest_path={json.dumps(str(asset.relative_to(repository.root)))}",
        f"data.dataset_root={json.dumps(cfg['data']['dataset_root'])}",
        f"task.method={method}", f"data.label_fraction={fraction}",
        f"data.label_unit={cfg['calibration']['label_unit']}",
        f"data.view_seed={cfg['calibration']['view_seed']}", f"run.seed={seed}",
        f"data.train_battery_count={json.dumps(train_battery_count)}",
        f"data.train_battery_indices={json.dumps(cfg['calibration']['train_battery_indices'])}",
        f"data.battery_selection_seed={battery_selection_seed}",
        f"data.physics_scope={cfg['calibration']['physics_scope']}",
        "execution.post_fit_test=false", "run.ckpt_path=null",
    ]
    if method in UNLABELED_METHODS:
        overrides += [
            "data.validation_label_fraction=0", "task.profile=recovery",
            "task.beta=0", "task.monitor=val_objective",
        ]
    training_cfg = to_plain_dict(compose_config(
        repository.root / "configs", config_name=name, overrides=overrides,
    ))
    write_yaml(job_dir / "training_config.yaml", training_cfg)
    started = time.perf_counter()
    result = dict(run_train(training_cfg, context=repository))
    result["training_wall_seconds"] = time.perf_counter() - started
    last = torch.load(result["last_checkpoint"], map_location="cpu", weights_only=True)
    result["optimizer_updates"] = last["global_step"]
    result["completed_epochs"] = last["epoch"] + 1
    write_yaml(job_dir / "training_result.yaml", result)
    model = initialize_model(
        build_model(manifest["model"]), result["best_checkpoint"], checkpoint_prefix="model.",
    )
    trainable = {f"solution_u.{name}" for name, _ in source.solution_u.named_parameters()}
    before, after = source.state_dict(), model.state_dict()
    for key in before:
        if key not in trainable and not torch.equal(before[key], after[key]):
            raise ValueError(f"frozen model state changed during calibration: {key}")
    if state_hash(source.dynamical_F) != state_hash(model.dynamical_F):
        raise ValueError("DDMM changed during postcalibration")
    return model, training_cfg, result


def _freeze_member(member):
    manifest = read_yaml(member["manifest"])
    return {
        **member, "manifest_sha256": file_hashe(member["manifest"]),
        "weights_sha256": manifest["weights"]["sha256"],
    }


def _generate_members(cfg, repository, dataset, run, provenance):
    members = []
    settings = cfg["calibration"]
    for index, source in enumerate(cfg["sources"]):
        path = _asset_path(source["manifest_path"], repository)
        model, manifest = load_model_asset(path)
        compact = isinstance(model.solution_u, CompactKAN)
        quantized = isinstance(model.solution_u, LUTKAN) and model.solution_u.bitwidth is not None
        if not compact and not quantized and any(method != "none" for method in settings["methods"]):
            raise ValueError("only compact models and B4/B8/B16 LUTs can be calibrated")
        upstream = manifest.get("provenance", {})
        recorded_dataset = upstream.get("dataset_manifest_sha256")
        if recorded_dataset is not None and recorded_dataset != provenance["dataset_manifest_sha256"]:
            raise ValueError("source asset and calibration dataset versions differ")
        recorded_splits = dict(upstream.get("training_data_sha256", {}))
        if upstream.get("train_npz_sha256") is not None:
            recorded_splits["train"] = upstream["train_npz_sha256"]
        for role, digest in recorded_splits.items():
            if digest != provenance["training_data_sha256"][role]:
                raise ValueError(f"source asset and calibration {role} data differ")
        common = {
            "source_id": source["id"], "label_unit": settings["label_unit"],
            "retention": source.get("retention", upstream.get("retention")),
            "resolution": getattr(model.solution_u, "resolution", None),
            "bitwidth": getattr(model.solution_u, "bitwidth", None),
        }
        members.append(_freeze_member({
            **common, "id": f"s{index}_none", "method": "none",
            "profile": "uncalibrated", "seed": None, "label_fraction": None,
            "train_battery_count": None, "train_battery_indices": [],
            "battery_selection_seed": None, "physics_scope": "not_applicable",
            "group": f"{source['id']}/none", "manifest": str(path),
        }))
        full_graph = compact and len(model.solution_u.active_edges) == sum(
            left * right for left, right in zip(model.solution_u.widths, model.solution_u.widths[1:])
        )
        if full_graph and settings["skip_unpruned_compact"]:
            continue
        for method, fraction, seed, count, selection_seed in _training_specs(settings):
            token = _selection_token(settings, count, selection_seed)
            suffix = f"_{token}" if token != "all" else ""
            key = f"s{index}{suffix}_{method}_L{fraction:g}_seed{seed}"
            calibrated, training_cfg, training_result = _train_asset(
                cfg, repository, path, manifest, method, fraction, seed, run.path / "jobs" / key,
                train_battery_count=count, battery_selection_seed=selection_seed,
            )
            profile = training_cfg["task"]["profile"]
            views = read_yaml(Path(training_result["run_dir"]) / "data_views/views.yaml")
            selection = views["train"]["battery_selection"]
            calibration = {
                "method": method, "profile": profile, "label_unit": settings["label_unit"],
                "label_fraction": fraction, "view_seed": settings["view_seed"], "seed": seed,
                "validation_label_fraction": views["val"]["requested_label_fraction"],
                "train_battery_selection": selection, "physics_scope": settings["physics_scope"],
                "best_checkpoint": training_result["best_checkpoint"],
                "selection": training_result["selection"],
                "views": views,
                "training_wall_seconds": training_result["training_wall_seconds"],
                "optimizer_updates": training_result["optimizer_updates"],
                "completed_epochs": training_result["completed_epochs"],
            }
            if method == "physics_anchor":
                calibration["physical_anchor"] = {
                    "target_soh": training_cfg["task"]["anchor_soh"],
                    "weight": training_cfg["task"]["anchor_weight"],
                    "policy": views["train"]["physical_anchor"]["policy"],
                    "target_source": "configured_soh_prior_not_measured_labels",
                }
            asset = save_model_asset(
                run.path / "assets" / key, calibrated, manifest["model"],
                kind="calibrated_compact" if compact else "calibrated_quantized_lut",
                provenance={
                    **upstream, **provenance, "upstream_provenance": upstream,
                    "parent_asset": str(path), "parent_manifest_sha256": file_hashe(path),
                    "retention": common["retention"], "calibration": calibration,
                },
            )
            members.append(_freeze_member({
                **common, "id": key, "method": method, "profile": profile, "seed": seed,
                "label_fraction": fraction,
                "train_battery_count": selection["selected_battery_count"],
                "train_battery_indices": selection["selected_battery_indices"],
                "train_battery_selection": selection,
                "battery_selection_seed": selection_seed,
                "physics_scope": settings["physics_scope"],
                "group": (
                    f"{source['id']}/{profile}/{method}/{settings['label_unit']}/L{fraction:g}"
                    f"/train_{token}/physics_{settings['physics_scope']}"
                ),
                "manifest": str(asset),
            }))
    return members


def _cascade(cfg, repository, members):
    """按已校准紧凑父资产重新转换，再校准量化表；子过程不打开评价角色。"""
    descendants = []
    for parent in members:
        model, _ = load_model_asset(parent["manifest"])
        if not isinstance(model.solution_u, CompactKAN):
            continue
        conversion = to_plain_dict(compose_config(
            repository.root / "configs", config_name=cfg["cascade"]["compression_config"],
            overrides=cfg["cascade"]["overrides"],
        ))
        conversion["source"].update({
            "checkpoint": None,
            "manifest_path": str(Path(parent["manifest"]).relative_to(repository.root)),
            "dataset_root": cfg["data"]["dataset_root"],
        })
        conversion["compression"]["stage"] = "lut"
        conversion["evaluation"]["enabled"] = False
        converted = run_compress(conversion, context=repository)
        child = deepcopy(cfg)
        child["cascade"]["enabled"] = False
        child["evaluation"]["splits"] = []
        selection = parent.get("train_battery_selection")
        if selection is not None and selection["mode"] != "all":
            # 已恢复父模型的后代沿用同一训练电池集合，不能在级联中偷偷扩大范围。
            child["calibration"]["train_battery_counts"] = [None]
            child["calibration"]["train_battery_indices"] = parent["train_battery_indices"]
            child["calibration"]["battery_selection_seeds"] = [parent["battery_selection_seed"]]
        child["sources"] = [{
            "id": f"{parent['id']}/{member['id']}", "retention": parent["retention"],
            "manifest_path": str(Path(member["manifest"]).relative_to(repository.root)),
        } for member in converted["members"] if member["kind"] == "quantized_lut"]
        result = run_postcalibration(child, context=repository)
        for member in result["members"]:
            descendants.append({**member, "id": f"{parent['id']}_lut_{member['id']}"})
    return descendants


def run_postcalibration(cfg: dict[str, Any], *, context: RepositoryContext | None = None):
    """显式输入资产 → 原 run_train 校准 → 冻结 → 完整回归/拐点评价。

    每次创建新阶段现场，单个训练任务仍可通过标准 dltrain checkpoint 续训。
    正式矩阵规模来自配置，不默认搜索资产或启动所有 M/R/B 的笛卡尔积。
    """
    repository = context if context is not None else require_repository_root()
    validate_postcalibration_config(cfg, repository)
    dataset = (repository.root / cfg["data"]["dataset_root"]).resolve()
    run = prepare_run(cfg, repository)
    write_yaml(run.path / "config.yaml", cfg)
    result = {"status": "running", "run_dir": str(run.path), "members": []}
    write_yaml(run.path / "postcalibration_result.yaml", result)
    try:
        provenance = _provenance(repository, dataset, cfg)
        write_yaml(run.path / "provenance.yaml", provenance)
        members = _generate_members(cfg, repository, dataset, run, provenance)
        if cfg["cascade"]["enabled"]:
            members += _cascade(cfg, repository, members)
        for role, expected in provenance["training_data_sha256"].items():
            if file_hashe(dataset / role / f"{role}.npz") != expected:
                raise ValueError("calibration data changed during training")
        frozen = {
            "members": members, "dataset_manifest_sha256": file_hashe(dataset / "dataset.yaml"),
            "evaluation_npz_sha256": {
                split: file_hashe(dataset / split / f"{split}.npz")
                for split in cfg["evaluation"]["splits"]
            },
        }
        write_yaml(run.path / "frozen_models.yaml", frozen)
        evaluation = evaluate_calibration_assets(
            frozen, dataset, run.path / "evaluation", splits=cfg["evaluation"]["splits"],
            device=cfg["evaluation"]["device"], batch_size=cfg["evaluation"]["batch_size"],
            oracle_samples=cfg["evaluation"]["oracle_samples"],
        )
        result.update({
            "status": "success", "members": members, "evaluation": evaluation,
            "evaluation_status": "completed" if cfg["evaluation"]["splits"] else "not_requested",
        })
        write_yaml(run.path / "postcalibration_result.yaml", result)
        return result
    except BaseException as error:
        result.update({
            "status": "interrupted" if isinstance(error, (KeyboardInterrupt, InterruptedError)) else "failed",
            "error": {"type": type(error).__name__, "message": str(error)},
        })
        write_yaml(run.path / "postcalibration_result.yaml", result)
        raise
