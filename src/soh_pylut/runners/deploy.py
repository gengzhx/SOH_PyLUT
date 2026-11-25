"""单模型 MCU 部署、体积核算、宿主机/云端 Wokwi/本地硬件测速公共编排器。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from soh_pylut.deployment.builder import build_case_firmware, build_empty_harness_baseline
from soh_pylut.deployment.codegen import export_case_header
from soh_pylut.deployment.hardware import upload_and_capture_hardware
from soh_pylut.deployment.host_benchmark import benchmark_pytorch_cpu, run_host_benchmark
from soh_pylut.deployment.loader import load_solution_for_deployment
from soh_pylut.deployment.wokwi import run_wokwi_simulation
from soh_pylut.evaluation.deployment import (
    export_deployment_reports,
    format_deployment_terminal_summary,
)
from soh_pylut.runtime.context import RepositoryContext, require_repository_root
from soh_pylut.runtime.paths import resolve_path
from soh_pylut.utils.io import write_yaml


def run_deploy(
    cfg: Mapping[str, Any],
    *,
    context: RepositoryContext | None = None,
) -> dict[str, Any]:
    """执行单个模型在指定 MCU 目标上的体积核算、宿主机核验、云端仿真与本地实机部署。"""
    repository = context if context is not None else require_repository_root()
    source = cfg["source"]
    timing = cfg["timing"]
    targets = list(cfg.get("targets", ["rp2040", "esp32s3"]))

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{timestamp}-{uuid4().hex[:8]}"
    output_dir = resolve_path(
        repository.root, Path(cfg["run"]["path"]) / cfg["run"]["name"] / run_id
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    write_yaml(output_dir / "config.yaml", dict(cfg))

    asset_path = (
        resolve_path(repository.root, source["asset_path"])
        if source.get("asset_path")
        else None
    )
    ckpt_path = (
        resolve_path(repository.root, source["checkpoint"])
        if source.get("checkpoint")
        else None
    )
    loaded = load_solution_for_deployment(
        asset_path=asset_path,
        checkpoint_path=ckpt_path,
        tag=source.get("tag"),
    )

    sample_payload = export_case_header(
        loaded,
        target="host",
        input_count=int(timing["input_count"]),
        input_seed=int(timing["input_seed"]),
        warmup_iters=int(timing["warmup_iters"]),
        repeats=int(timing["repeats"]),
        inner_iters=int(timing["inner_iters"]),
    )

    host_result: dict[str, Any] = {}
    pt_result: dict[str, Any] = {}
    if cfg.get("host", {}).get("enabled", True):
        host_result = run_host_benchmark(
            sample_payload,
            output_dir / "host_parity",
            warmup_iters=int(timing["warmup_iters"]),
            repeats=int(timing["repeats"]),
            inner_iters=int(timing["inner_iters"]),
        )
        if cfg.get("host", {}).get("benchmark_pytorch", True):
            pt_result = benchmark_pytorch_cpu(
                loaded,
                sample_payload.inputs,
                warmup_iters=int(timing["warmup_iters"]),
                repeats=int(timing["repeats"]),
                inner_iters=int(timing["inner_iters"]),
            )

    build_cfg = cfg.get("build", {})
    enable_display = bool(build_cfg.get("enable_display", True))
    build_enabled = bool(build_cfg.get("enabled", True))
    pio_jobs = int(build_cfg.get("jobs", 2))
    core_dir = (
        resolve_path(repository.root, build_cfg["platformio_core_dir"])
        if build_cfg.get("platformio_core_dir")
        else None
    )

    wokwi_cfg = cfg.get("wokwi", {})
    hw_cfg = cfg.get("hardware", {})

    records: list[dict[str, Any]] = []
    for target in targets:
        target_payload = export_case_header(
            loaded,
            target=target,
            inputs=sample_payload.inputs,
            warmup_iters=int(timing["warmup_iters"]),
            repeats=int(timing["repeats"]),
            inner_iters=int(timing["inner_iters"]),
        )
        case_dir = output_dir / "cases" / target / target_payload.case_id

        size_res: dict[str, Any] = {
            "payload_bytes": target_payload.payload_bytes,
            "payload_breakdown": target_payload.payload_breakdown,
            "working_ram_bytes": target_payload.working_ram_bytes,
        }
        if build_enabled:
            empty_base = (
                build_empty_harness_baseline(
                    output_dir,
                    target=target,
                    enable_display=enable_display,
                    core_dir=core_dir,
                    jobs=pio_jobs,
                )
                if build_cfg.get("measure_empty_baseline", True)
                else None
            )
            size_res = build_case_firmware(
                case_dir,
                target_payload,
                target=target,
                enable_display=enable_display,
                empty_baseline=empty_base,
                core_dir=core_dir,
                jobs=pio_jobs,
            )

        wokwi_res: dict[str, Any] = {}
        if wokwi_cfg.get("enabled", False) and size_res.get("deployable"):
            wokwi_res = run_wokwi_simulation(
                case_dir,
                target=target,
                repeats=int(timing["repeats"]),
                inner_iters=int(timing["inner_iters"]),
                input_count=int(timing["input_count"]),
                timeout_ms=int(wokwi_cfg.get("timeout_ms", 15000)),
                wokwi_cli=wokwi_cfg.get("cli"),
            )

        hw_res: dict[str, Any] = {}
        if (
            hw_cfg.get("enabled", False)
            and size_res.get("deployable")
            and hw_cfg.get("target") in (None, target)
        ):
            hw_res = upload_and_capture_hardware(
                case_dir,
                target=target,
                port=hw_cfg.get("port"),
                baud=int(hw_cfg.get("baud", 115200)),
                timeout_s=float(hw_cfg.get("timeout_s", 60.0)),
                repeats=int(timing["repeats"]),
                inner_iters=int(timing["inner_iters"]),
                input_count=int(timing["input_count"]),
                upload=bool(hw_cfg.get("upload", True)),
                core_dir=core_dir,
            )

        records.append({
            "tag": loaded.tag,
            "target": target,
            "representation": loaded.representation,
            "active_edge_count": loaded.active_edge_count,
            "size": size_res,
            "host": host_result,
            "pytorch_cpu": pt_result,
            "wokwi": wokwi_res,
            "hardware": hw_res,
            "case_dir": str(case_dir),
        })

    report = export_deployment_reports(records, output_dir / "summary")
    from soh_pylut.evaluation.deployment import flatten_deployment_row

    table_str = format_deployment_terminal_summary([flatten_deployment_row(r) for r in records])
    print(table_str)

    result = {
        "status": "success",
        "output_dir": str(output_dir),
        "tag": loaded.tag,
        "representation": loaded.representation,
        "payload_bytes": sample_payload.payload_bytes,
        "records": records,
        "report": report,
    }
    write_yaml(output_dir / "deploy_result.yaml", result)
    return result
