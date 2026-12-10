"""MCU 真实部署体积三级核算（纯模型 payload、ELF/Map 段归因、完整固件与 FPU 审计）。"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Iterable, Mapping

# 仅匹配行首水平缩进的输入段，避免跨空行把 RP2040 孤儿输出段与输入段重复累加
_MAP_RODATA_SOH_RE = re.compile(
    r"^[ \t]+\.rodata\.soh_model\S*\s+0x[0-9A-Fa-f]+\s+(0x[0-9A-Fa-f]+)",
    re.MULTILINE,
)
_SIZE_TABLE_RE = re.compile(
    r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+[0-9a-fA-F]+\s+[^\s]+$",
    re.MULTILINE,
)
_OFFICIAL_RAM_RE = re.compile(r"RAM:\s+\[[^\]]*\].*?used\s+(\d+)\s+bytes")
_OFFICIAL_FLASH_RE = re.compile(r"Flash:\s+\[[^\]]*\].*?used\s+(\d+)\s+bytes")


def parse_pio_size(text: str, *, target: str | None = None) -> dict[str, int]:
    """解析 PlatformIO `pio run -t size` 输出中的 text/data/bss 及官方 Flash/RAM 占用。

    RP2040 (`framework-arduino-mbed`) 保留了大量 `.text.*`/`.rodata.*` 孤儿段，
    PlatformIO `raspberrypi` 平台的 `SIZEPROGREGEXP` 未覆盖这些段，导致 `Flash:`
    行严重低估；因此对 `rp2040` 在存在 Berkeley `size` 表时以 `text + data` 为准。
    """
    metrics: dict[str, int] = {}
    table = _SIZE_TABLE_RE.search(text)
    if table:
        t_bytes, d_bytes, b_bytes, dec_bytes = (int(table.group(i)) for i in range(1, 5))
        metrics.update({
            "text_bytes": t_bytes,
            "data_bytes": d_bytes,
            "bss_bytes": b_bytes,
            "dec_bytes": dec_bytes,
            "flash_bytes": t_bytes + d_bytes,
            "ram_bytes": d_bytes + b_bytes,
        })
    official_ram = _OFFICIAL_RAM_RE.search(text)
    official_flash = _OFFICIAL_FLASH_RE.search(text)
    if official_ram:
        metrics["ram_bytes"] = int(official_ram.group(1))
    if official_flash and (target != "rp2040" or "flash_bytes" not in metrics):
        metrics["flash_bytes"] = int(official_flash.group(1))
    return metrics


def parse_model_rodata_from_map(map_path: Path) -> int | None:
    """从 GNU Linker Map 中累加 .rodata.soh_model* 输入段在目标芯片上的对齐后字节数。"""
    if not map_path.is_file():
        return None
    text = map_path.read_text(encoding="utf-8", errors="replace")
    matches = _MAP_RODATA_SOH_RE.findall(text)
    if not matches:
        return None
    return sum(int(val, 16) for val in matches)


def find_toolchain_binary(candidates: Iterable[str], core_dir: Path | None = None) -> str | None:
    """在 PATH 与 PlatformIO packages 目录中定位目标芯片的 objdump / readelf。"""
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
        if core_dir is not None:
            packages = core_dir / "packages"
            if packages.is_dir():
                for path in packages.glob(f"toolchain-*/bin/{candidate}"):
                    if path.is_file() and os.access(path, os.X_OK):
                        return str(path)
                for path in packages.glob(f"toolchain-*/*/bin/{candidate.split('-')[-1]}"):
                    if path.is_file() and os.access(path, os.X_OK):
                        return str(path)
    return None


def audit_fpu_capability(
    case_dir: Path,
    target_profile: Mapping[str, Any],
    elf_path: Path,
    core_dir: Path | None = None,
) -> dict[str, Any]:
    """反汇编 firmware.elf，核验目标芯片是否按预期使用硬件 FPU 或软浮点。"""
    objdump = find_toolchain_binary(target_profile.get("objdump_candidates", ()), core_dir)
    result: dict[str, Any] = {
        "expected_has_fpu": bool(target_profile.get("has_fpu")),
        "official_isa": target_profile.get("official_isa"),
        "objdump": objdump or "UNAVAILABLE",
        "status": "UNKNOWN",
        "fpu_instruction_tokens": [],
        "soft_float_symbols": [],
    }
    if not objdump or not elf_path.is_file():
        result["status"] = "SKIPPED_TOOL_UNAVAILABLE"
        return result

    disasm = subprocess.run(
        [objdump, "-d", str(elf_path)],
        cwd=str(case_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    low = (disasm.stdout + "\n" + disasm.stderr).lower()
    fpu_tokens = sorted(
        {t for t in ("add.s", "mul.s", "madd.s", "div.s", "sqrt.s", "fmac.s", "vadd", "vmul") if t in low}
    )
    soft_tokens = sorted(
        {
            t
            for t in (
                "__addsf3",
                "__subsf3",
                "__mulsf3",
                "__divsf3",
                "__aeabi_fadd",
                "__aeabi_fmul",
            )
            if t in low
        }
    )
    result["fpu_instruction_tokens"] = fpu_tokens
    result["soft_float_symbols"] = soft_tokens
    if result["expected_has_fpu"]:
        result["status"] = "PASS" if fpu_tokens else "FAILED_CAPABILITY"
    else:
        result["status"] = "PASS" if not fpu_tokens else "FAILED_CAPABILITY"
    return result


def compute_mcu_size_report(
    *,
    payload_bytes: int,
    payload_breakdown: Mapping[str, int],
    working_ram_bytes: int,
    size_metrics: Mapping[str, int],
    target_profile: Mapping[str, Any],
    map_path: Path | None = None,
    empty_baseline: Mapping[str, int] | None = None,
    capability: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """组装三级 MCU 真实部署体积报告并判定可部署性。"""
    flash_bytes = int(size_metrics.get("flash_bytes", 0))
    ram_bytes = int(size_metrics.get("ram_bytes", 0))
    reserved_stack = int(target_profile.get("reserved_stack_bytes", 4096))
    peak_ram = ram_bytes + reserved_stack

    compiled_rodata = parse_model_rodata_from_map(map_path) if map_path is not None else None
    delta_flash = (
        flash_bytes - int(empty_baseline["flash_bytes"])
        if empty_baseline and "flash_bytes" in empty_baseline and flash_bytes > 0
        else None
    )
    delta_ram = (
        ram_bytes - int(empty_baseline["ram_bytes"])
        if empty_baseline and "ram_bytes" in empty_baseline and ram_bytes > 0
        else None
    )

    flash_cap = int(target_profile["flash_capacity_bytes"])
    ram_cap = int(target_profile["ram_capacity_bytes"])
    within_capacity = 0 < flash_bytes <= flash_cap and peak_ram <= ram_cap
    cap_ok = capability is None or capability.get("status") in {"PASS", "SKIPPED_TOOL_UNAVAILABLE"}
    deployable = within_capacity and cap_ok

    reason = None
    if flash_bytes <= 0:
        reason = "build_failed_or_missing_size"
    elif flash_bytes > flash_cap:
        reason = "flash_capacity_exceeded"
    elif peak_ram > ram_cap:
        reason = "ram_capacity_exceeded"
    elif not cap_ok:
        reason = "capability_audit_failed"

    return {
        "evidence_source": "mcu_payload_and_cross_compiled_elf",
        "payload_bytes": int(payload_bytes),
        "payload_breakdown": dict(payload_breakdown),
        "working_ram_bytes": int(working_ram_bytes),
        "compiled_model_rodata_bytes": compiled_rodata,
        "delta_flash_bytes": delta_flash,
        "delta_ram_bytes": delta_ram,
        "firmware_flash_bytes": flash_bytes,
        "firmware_ram_bytes": ram_bytes,
        "peak_working_ram_bytes": peak_ram,
        "flash_capacity_bytes": flash_cap,
        "ram_capacity_bytes": ram_cap,
        "flash_utilization": flash_bytes / flash_cap if flash_cap else 0.0,
        "ram_utilization": peak_ram / ram_cap if ram_cap else 0.0,
        "deployable": deployable,
        "deploy_status": "DEPLOYABLE" if deployable else "NOT_DEPLOYABLE",
        "reason": reason,
    }
