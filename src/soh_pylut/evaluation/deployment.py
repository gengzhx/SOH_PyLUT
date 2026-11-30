"""MCU 部署评价汇总、终端报表展示与体积-速度 Pareto 前沿提取。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from soh_pylut.utils.io import write_csv, write_yaml


def flatten_deployment_row(record: Mapping[str, Any]) -> dict[str, Any]:
    """将单个部署结果扁平化为结构化汇总行。"""
    size = record.get("size") or {}
    host = record.get("host") or {}
    pt = record.get("pytorch_cpu") or {}
    wokwi = record.get("wokwi") or {}
    hw = record.get("hardware") or {}
    return {
        "tag": record.get("tag"),
        "target": record.get("target"),
        "compression_type": record.get("compression_type"),
        "representation": record.get("representation"),
        "retention": record.get("retention"),
        "resolution": record.get("resolution"),
        "bitwidth": record.get("bitwidth"),
        "active_edge_count": record.get("active_edge_count"),
        "payload_bytes": size.get("payload_bytes"),
        "working_ram_bytes": size.get("working_ram_bytes"),
        "compiled_model_rodata_bytes": size.get("compiled_model_rodata_bytes"),
        "delta_flash_bytes": size.get("delta_flash_bytes"),
        "delta_ram_bytes": size.get("delta_ram_bytes"),
        "firmware_flash_bytes": size.get("firmware_flash_bytes"),
        "firmware_ram_bytes": size.get("firmware_ram_bytes"),
        "peak_working_ram_bytes": size.get("peak_working_ram_bytes"),
        "deployable": size.get("deployable"),
        "deploy_status": size.get("deploy_status"),
        "host_status": host.get("status"),
        "host_c_median_us": host.get("latency_median_us"),
        "pytorch_cpu_median_us": pt.get("latency_median_us"),
        "wokwi_status": wokwi.get("status"),
        "wokwi_median_us": wokwi.get("latency_median_us"),
        "wokwi_mean_us": wokwi.get("latency_mean_us"),
        "wokwi_std_us": wokwi.get("latency_std_us"),
        "wokwi_sps": wokwi.get("throughput_sps"),
        "hardware_status": hw.get("status"),
        "hardware_median_us": hw.get("latency_median_us"),
        "hardware_mean_us": hw.get("latency_mean_us"),
        "hardware_std_us": hw.get("latency_std_us"),
        "hardware_sps": hw.get("throughput_sps"),
        "case_dir": record.get("case_dir"),
    }


def compute_pareto_frontier(
    rows: Sequence[Mapping[str, Any]],
    *,
    latency_key: str = "wokwi_median_us",
) -> list[dict[str, Any]]:
    """按 (payload_bytes, firmware_flash_bytes, latency) 计算非支配 Pareto 最优配置。"""
    pareto: list[dict[str, Any]] = []
    targets = sorted({str(r["target"]) for r in rows if r.get("target")})
    for target in targets:
        candidates = [
            r
            for r in rows
            if r.get("target") == target
            and r.get("deployable") is True
            and r.get("payload_bytes") is not None
            and r.get("firmware_flash_bytes") is not None
            and r.get(latency_key) is not None
        ]
        for row in candidates:
            pt = (
                float(row["payload_bytes"]),
                float(row["firmware_flash_bytes"]),
                float(row[latency_key]),
            )
            dominated = any(
                other is not row
                and all(
                    a <= b
                    for a, b in zip(
                        (
                            float(other["payload_bytes"]),
                            float(other["firmware_flash_bytes"]),
                            float(other[latency_key]),
                        ),
                        pt,
                    )
                )
                and any(
                    a < b
                    for a, b in zip(
                        (
                            float(other["payload_bytes"]),
                            float(other["firmware_flash_bytes"]),
                            float(other[latency_key]),
                        ),
                        pt,
                    )
                )
                for other in candidates
            )
            if not dominated:
                pareto.append(dict(row))
    return pareto


def format_deployment_terminal_summary(rows: Sequence[Mapping[str, Any]]) -> str:
    """格式化终端可直观查看的体积与单次推理速度对比表。"""
    if not rows:
        return "No deployment results."
    header = (
        f"{'Tag':<18} {'Target':<8} {'Repr':<13} {'Payload(B)':>10} "
        f"{'Flash(B)':>10} {'Host(us)':>10} {'Wokwi(us)':>10} {'HW(us)':>10}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for r in rows:
        def _fmt_num(val: Any, fmt: str) -> str:
            return format(val, fmt) if isinstance(val, (int, float)) else "-"

        lines.append(
            f"{str(r.get('tag', '')):<18} "
            f"{str(r.get('target', '')):<8} "
            f"{str(r.get('representation', '')):<13} "
            f"{_fmt_num(r.get('payload_bytes'), 'd'):>10} "
            f"{_fmt_num(r.get('firmware_flash_bytes'), 'd'):>10} "
            f"{_fmt_num(r.get('host_c_median_us'), '.2f'):>10} "
            f"{_fmt_num(r.get('wokwi_median_us'), '.2f'):>10} "
            f"{_fmt_num(r.get('hardware_median_us'), '.2f'):>10}"
        )
    lines.append(sep)
    return "\n".join(lines)


def export_deployment_reports(
    records: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
) -> dict[str, Any]:
    """将全量部署体积、各端测速与 Pareto 汇总保存为 CSV/YAML。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    flat = [flatten_deployment_row(r) for r in records]
    pareto_wokwi = compute_pareto_frontier(flat, latency_key="wokwi_median_us")
    pareto_hw = compute_pareto_frontier(flat, latency_key="hardware_median_us")

    write_csv(out / "deployment_summary.csv", flat)
    write_yaml(out / "deployment_summary.yaml", flat)
    if pareto_wokwi:
        write_csv(out / "pareto_wokwi.csv", pareto_wokwi)
    if pareto_hw:
        write_csv(out / "pareto_hardware.csv", pareto_hw)

    return {
        "row_count": len(flat),
        "summary_csv": str(out / "deployment_summary.csv"),
        "summary_yaml": str(out / "deployment_summary.yaml"),
        "pareto_wokwi_count": len(pareto_wokwi),
        "pareto_hardware_count": len(pareto_hw),
    }
