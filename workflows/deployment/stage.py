"""MCU 部署评测工作流核心阶段实现（体积核算、宿主机/Wokwi/实机测速与 Pareto 汇总）。"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import yaml

from soh_pylut.deployment.builder import build_case_firmware, build_empty_harness_baseline
from soh_pylut.deployment.codegen import export_case_header
from soh_pylut.deployment.hardware import upload_and_capture_hardware
from soh_pylut.deployment.host_benchmark import benchmark_pytorch_cpu, run_host_benchmark
from soh_pylut.deployment.loader import load_solution_for_deployment
from soh_pylut.deployment.wokwi import run_wokwi_simulation
from soh_pylut.evaluation.deployment import (
    export_deployment_reports,
    flatten_deployment_row,
    format_deployment_terminal_summary,
)
from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.io import read_yaml, write_yaml
from workflows._common import infer_compression_type, prepare_workflow_dir


def prepare_deployment_workflow(
    cfg: Mapping[str, Any],
    repository: RepositoryContext,
    resume_dir: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """创建部署工作流目录并保存配置快照；续跑时直接读取原快照。"""
    return prepare_workflow_dir(cfg, repository, resume_dir)


def _should_include_entry(comp_type: str, cfg: Mapping[str, Any]) -> bool:
    include_float_lut = bool(cfg.get("include_float_lut", False))
    include_lut_only = bool(cfg.get("include_lut_only", include_float_lut))
    include_prune_only = bool(cfg.get("include_prune_only", cfg.get("include_compact", True)))
    include_quant_only = bool(cfg.get("include_quant_only", True))
    include_mrb_quant_lut = bool(cfg.get("include_mrb_quant_lut", True))

    if comp_type == "mrb_quant_lut":
        return include_mrb_quant_lut
    if comp_type == "prune_only":
        return include_prune_only
    if comp_type in ("quant_only", "prune_quant"):
        return include_quant_only
    if comp_type == "lut_only":
        return include_lut_only or include_float_lut
    if comp_type == "float_lut":
        return include_float_lut
    return True


def collect_deployment_items(
    cfg: Mapping[str, Any],
    repository: RepositoryContext,
) -> list[dict[str, Any]]:
    """从 calibrated_index / compression_index / source_checkpoint 按压缩类别组装待评测清单。"""
    items: list[dict[str, Any]] = []
    smoke_tags = set(cfg["smoke_tags"]) if cfg.get("smoke_tags") else None
    include_dense = bool(cfg.get("include_dense", bool(cfg.get("source_checkpoint"))))

    if cfg.get("source_checkpoint") and include_dense:
        ckpt = str(resolve_path(repository.root, cfg["source_checkpoint"]))
        if smoke_tags is None or "dense_pikan" in smoke_tags:
            items.append({
                "tag": "dense_pikan",
                "compression_type": "dense",
                "checkpoint": ckpt,
                "asset": None,
                "retention": 100.0,
                "resolution": None,
                "bitwidth": None,
            })

    index_path = cfg.get("calibrated_index") or cfg.get("compression_index")
    if index_path:
        resolved_index = resolve_path(repository.root, index_path)
        entries = read_yaml(resolved_index)["models"]
        for entry in entries:
            tag = str(entry.get("source_tag") or entry["tag"])
            comp_type = infer_compression_type(entry)
            if not _should_include_entry(comp_type, cfg):
                continue
            if smoke_tags is not None and tag not in smoke_tags:
                continue
            items.append({
                "tag": tag,
                "compression_type": comp_type,
                "asset": str(resolve_path(repository.root, entry["asset"])),
                "checkpoint": None,
                "retention": entry.get("retention"),
                "resolution": entry.get("resolution"),
                "bitwidth": entry.get("bitwidth"),
            })

    if not items:
        raise ValueError("no deployment items collected; check calibrated_index / compression_index / smoke_tags")
    return items


def _records_path(output: Path) -> Path:
    return output / "deployment_records.yaml"


def _load_or_init_records(
    output: Path,
    items: Sequence[Mapping[str, Any]],
    targets: Sequence[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    path = _records_path(output)
    if path.is_file():
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        rows = raw["records"] if isinstance(raw, dict) and "records" in raw else raw
        return {(str(r["tag"]), str(r["target"])): r for r in rows}
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        for target in targets:
            table[(str(item["tag"]), str(target))] = {
                "tag": item["tag"],
                "target": target,
                "compression_type": item.get("compression_type"),
                "retention": item.get("retention"),
                "resolution": item.get("resolution"),
                "bitwidth": item.get("bitwidth"),
                "asset": item.get("asset"),
                "checkpoint": item.get("checkpoint"),
                "representation": None,
                "active_edge_count": None,
                "size": {},
                "host": {},
                "pytorch_cpu": {},
                "wokwi": {},
                "hardware": {},
                "case_dir": None,
            }
    return table


def _save_records(output: Path, table: Mapping[tuple[str, str], dict[str, Any]]) -> None:
    write_yaml(_records_path(output), {"records": list(table.values())})


def run_deployment_workflow(
    cfg: Mapping[str, Any],
    *,
    repository: RepositoryContext | None = None,
    context: RepositoryContext | None = None,
    resume_dir: Path | None = None,
) -> dict[str, Any]:
    """执行五阶段可断点续跑的批量 MCU 部署评测工作流。"""
    from soh_pylut.runtime.context import require_repository_root

    repo = repository or context or require_repository_root()
    output, active_cfg = prepare_deployment_workflow(cfg, repo, resume_dir=resume_dir)
    items = collect_deployment_items(active_cfg, repo)
    targets = list(active_cfg.get("targets", ["rp2040", "esp32s3"]))
    steps = list(active_cfg.get("steps", ["export_and_host", "build_and_size", "summarize"]))
    timing = active_cfg["timing"]
    build_cfg = active_cfg.get("build", {})
    enable_display = bool(build_cfg.get("enable_display", True))
    pio_jobs = int(build_cfg.get("jobs", 4))
    core_dir = (
        resolve_path(repo.root, build_cfg["platformio_core_dir"])
        if build_cfg.get("platformio_core_dir")
        else None
    )

    table = _load_or_init_records(output, items, targets)
    payload_cache: dict[tuple[str, str], Any] = {}

    def _get_payload(item: Mapping[str, Any], target: str):
        key = (str(item["tag"]), target)
        if key not in payload_cache:
            loaded = load_solution_for_deployment(
                asset_path=item.get("asset"),
                checkpoint_path=item.get("checkpoint"),
                tag=item["tag"],
            )
            payload_cache[key] = (
                loaded,
                export_case_header(
                    loaded,
                    target=target,
                    input_count=int(timing["input_count"]),
                    input_seed=int(timing["input_seed"]),
                    warmup_iters=int(timing["warmup_iters"]),
                    repeats=int(timing["repeats"]),
                    inner_iters=int(timing["inner_iters"]),
                ),
            )
        return payload_cache[key]

    if "export_and_host" in steps:
        host_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for item in items:
            tag = str(item["tag"])
            if tag not in host_cache:
                loaded, payload = _get_payload(item, targets[0])
                h_res = run_host_benchmark(
                    payload,
                    output / "host_parity" / tag,
                    warmup_iters=int(timing["warmup_iters"]),
                    repeats=int(timing["repeats"]),
                    inner_iters=int(timing["inner_iters"]),
                )
                pt_res = benchmark_pytorch_cpu(
                    loaded,
                    payload.inputs,
                    warmup_iters=int(timing["warmup_iters"]),
                    repeats=int(timing["repeats"]),
                    inner_iters=int(timing["inner_iters"]),
                )
                host_cache[tag] = (h_res, pt_res)
            for target in targets:
                loaded, payload = _get_payload(item, target)
                rec = table[(tag, target)]
                rec["representation"] = loaded.representation
                rec["active_edge_count"] = loaded.active_edge_count
                rec["host"] = host_cache[tag][0]
                rec["pytorch_cpu"] = host_cache[tag][1]
                rec["size"] = {
                    "payload_bytes": payload.payload_bytes,
                    "payload_breakdown": payload.payload_breakdown,
                    "working_ram_bytes": payload.working_ram_bytes,
                }
        _save_records(output, table)

    if "build_and_size" in steps:
        for target in targets:
            empty_base = (
                build_empty_harness_baseline(
                    output,
                    target=target,
                    enable_display=enable_display,
                    core_dir=core_dir,
                    jobs=pio_jobs,
                )
                if build_cfg.get("measure_empty_baseline", True)
                else None
            )
            ws = output / "build_workspace" / target
            for item in items:
                tag = str(item["tag"])
                rec = table[(tag, target)]
                if rec.get("size", {}).get("deploy_status") in {"DEPLOYABLE", "NOT_DEPLOYABLE"}:
                    continue
                loaded, payload = _get_payload(item, target)
                case_dir = output / "cases" / target / tag
                size_res = build_case_firmware(
                    case_dir,
                    payload,
                    target=target,
                    enable_display=enable_display,
                    build_workspace=ws,
                    empty_baseline=empty_base,
                    core_dir=core_dir,
                    jobs=pio_jobs,
                )
                rec["representation"] = loaded.representation
                rec["active_edge_count"] = loaded.active_edge_count
                rec["case_dir"] = str(case_dir)
                rec["size"] = size_res
                _save_records(output, table)

    if "wokwi_cloud" in steps:
        wokwi_cfg = active_cfg.get("wokwi", {})
        quota_stop = False
        for target in targets:
            for item in items:
                rec = table[(str(item["tag"]), target)]
                if rec.get("wokwi", {}).get("status") == "SUCCESS":
                    continue
                if not rec.get("size", {}).get("deployable") or not rec.get("case_dir"):
                    continue
                if quota_stop:
                    rec["wokwi"] = {"status": "SKIPPED_QUOTA_GLOBAL_STOP"}
                    continue
                w_res = run_wokwi_simulation(
                    rec["case_dir"],
                    target=target,
                    repeats=int(timing["repeats"]),
                    inner_iters=int(timing["inner_iters"]),
                    input_count=int(timing["input_count"]),
                    timeout_ms=int(wokwi_cfg.get("timeout_ms", 15000)),
                    wokwi_cli=wokwi_cfg.get("cli"),
                )
                rec["wokwi"] = w_res
                if w_res.get("status") == "QUOTA_REFUSED":
                    quota_stop = True
                _save_records(output, table)

    if "local_hardware" in steps:
        hw_cfg = active_cfg.get("hardware", {})
        hw_targets = [hw_cfg["target"]] if hw_cfg.get("target") else targets
        for target in hw_targets:
            for item in items:
                rec = table[(str(item["tag"]), target)]
                if rec.get("hardware", {}).get("status") == "SUCCESS":
                    continue
                if not rec.get("size", {}).get("deployable") or not rec.get("case_dir"):
                    continue
                hw_res = upload_and_capture_hardware(
                    rec["case_dir"],
                    target=target,
                    port=hw_cfg.get("port"),
                    baud=int(hw_cfg.get("baud", 115200)),
                    timeout_s=float(hw_cfg.get("timeout_s", 60.0)),
                    repeats=int(timing["repeats"]),
                    inner_iters=int(timing["inner_iters"]),
                    input_count=int(timing["input_count"]),
                    upload=bool(hw_cfg.get("upload", True)),
                    core_dir=core_dir,
                    reboot_bootsel_after=(target == "rp2040"),
                )
                rec["hardware"] = hw_res
                _save_records(output, table)

    records = list(table.values())
    report = {}
    if "summarize" in steps:
        report = export_deployment_reports(records, output / "evaluation")
        print(format_deployment_terminal_summary([flatten_deployment_row(r) for r in records]))

    return {
        "status": "success",
        "dataset": active_cfg.get("dataset"),
        "output_dir": str(output),
        "case_count": len(records),
        "report": report,
    }
