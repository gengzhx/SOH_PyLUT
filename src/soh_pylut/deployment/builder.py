"""PlatformIO 工程生成、共享缓存增量交叉编译与空骨架基线构建。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping

from soh_pylut.deployment.codegen import CasePayload
from soh_pylut.deployment.size import (
    audit_fpu_capability,
    compute_mcu_size_report,
    parse_pio_size,
)
from soh_pylut.deployment.targets import get_target_profile

FIRMWARE_DIR = Path(__file__).with_name("firmware")

EMPTY_CASE_HEADER = """#pragma once
#include <stdint.h>
#define SOH_CASE_ID "empty_harness"
#define SOH_MODEL_TAG "empty_harness"
#define SOH_TARGET "{target}"
#define SOH_REPRESENTATION "empty"
#define SOH_PAYLOAD_DIGEST "0000000000000000"
#define SOH_PAYLOAD_BYTES 0UL
#define SOH_LAYER_COUNT 1
#define SOH_INPUT_DIM 1
#define SOH_MAX_WIDTH 1
#define SOH_INPUT_COUNT 1
#define SOH_WARMUP 1
#define SOH_REPEATS 1
#define SOH_INNER 1
static const float SOH_INPUTS[1] = {{0.0f}};
static const float SOH_EXPECTED[1] = {{0.0f}};
static void soh_model_forward(const float* input, float* output, uint32_t*, uint32_t*) {{
  output[0] = input[0];
}}
"""


def find_pio_command() -> str | None:
    for candidate in (
        shutil.which("pio"),
        shutil.which("platformio"),
        str(Path(sys.executable).parent / "pio"),
    ):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def _render_platformio_ini(profile: Mapping[str, Any], *, enable_display: bool) -> str:
    flags = [
        "  -O3",
        "  -fno-fast-math",
        "  -fno-exceptions",
        "  -fno-rtti",
        "  -Wl,-Map=$BUILD_DIR/firmware.map",
    ]
    if enable_display and profile.get("display_macro"):
        flags.append(f"  -D{profile['display_macro']}=1")
    pins = profile.get("display_pins", {})
    if profile["target"] == "rp2040":
        for key in ("mosi", "sck", "cs", "dc", "rst", "bl"):
            if key in pins:
                flags.append(f"  -DSOH_LCD_{key.upper()}={pins[key]}")
    elif profile["target"] == "esp32s3":
        flags.extend(["  -DARDUINO_USB_CDC_ON_BOOT=1", "  -DARDUINO_USB_MODE=1"])
        if "sda" in pins:
            flags.append(f"  -DSOH_OLED_SDA={pins['sda']}")
        if "scl" in pins:
            flags.append(f"  -DSOH_OLED_SCL={pins['scl']}")
        if "addr" in pins:
            flags.append(f"  -DSOH_OLED_ADDR={pins['addr']}")

    extras: list[str] = []
    if profile["target"] == "esp32s3":
        extras = [
            "board_upload.flash_size = 16MB",
            "board_build.flash_mode = dio",
            "board_build.f_flash = 80000000L",
            "board_build.partitions = partitions.csv",
            "upload_speed = 460800",
        ]

    return "\n".join([
        "[platformio]",
        "default_envs = mcu",
        "",
        "[env:mcu]",
        f"platform = {profile['platform']}",
        f"board = {profile['board']}",
        f"framework = {profile['framework']}",
        "monitor_speed = 115200",
        "build_flags =",
        *flags,
        "build_unflags =",
        "  -ffast-math",
        *extras,
        "",
    ])


def _render_diagram_json(profile: Mapping[str, Any]) -> str:
    attrs: dict[str, Any] = {"cpuFrequency": profile["clock_profile"]}
    if profile["target"] == "esp32s3":
        attrs["serialInterface"] = "USB_SERIAL_JTAG"
    payload = {
        "version": 1,
        "author": "SOH_PyLUT Deployment",
        "editor": "wokwi",
        "parts": [
            {
                "type": profile["part_type"],
                "id": profile["part_id"],
                "top": 0,
                "left": 0,
                "attrs": attrs,
            }
        ],
        "connections": [],
    }
    return json.dumps(payload, sort_keys=True, indent=2) + "\n"


def _render_wokwi_toml(profile: Mapping[str, Any]) -> str:
    lines = ["[wokwi]", "version = 1", f'firmware = "{profile["firmware_file"]}"']
    if profile.get("elf_file"):
        lines.append(f'elf = "{profile["elf_file"]}"')
    return "\n".join(lines) + "\n"


def _write_esp32_partitions(project_dir: Path) -> None:
    (project_dir / "partitions.csv").write_text(
        "# Name, Type, SubType, Offset, Size, Flags\n"
        "nvs,      data, nvs,     0x9000,  0x5000,\n"
        "otadata,  data, ota,     0xe000,  0x2000,\n"
        "app0,     app,  ota_0,   0x10000, 0x700000,\n",
        encoding="utf-8",
    )


def _materialize_esp32_flasher_args(build_dir: Path, case_dir: Path) -> None:
    flash_files = {
        "0x0": "bootloader.bin",
        "0x8000": "partitions.bin",
        "0x10000": "firmware.bin",
    }
    for name in flash_files.values():
        src = build_dir / name
        if src.is_file():
            shutil.copy2(src, case_dir / name)
    flasher_args = {
        "flash_files": flash_files,
        "flash_settings": {"flash_size": "16MB", "flash_mode": "dio", "flash_freq": "80m"},
    }
    (case_dir / "flasher_args.json").write_text(
        json.dumps(flasher_args, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def materialize_pio_project(
    case_dir: Path,
    *,
    target: str,
    header_text: str,
    enable_display: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """将完整可独立编译/仿真/烧录的 PlatformIO 工程物化到 case_dir。"""
    profile = get_target_profile(target)
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "src").mkdir(exist_ok=True)
    (case_dir / "include").mkdir(exist_ok=True)

    for fname in ("font6x8.h", "display_st7789.h", "display_ssd1306.h"):
        shutil.copy2(FIRMWARE_DIR / fname, case_dir / "include" / fname)
    shutil.copy2(FIRMWARE_DIR / "main.cpp", case_dir / "src" / "main.cpp")
    (case_dir / "include" / "case_data.h").write_text(header_text, encoding="utf-8")
    (case_dir / "platformio.ini").write_text(
        _render_platformio_ini(profile, enable_display=enable_display), encoding="utf-8"
    )
    (case_dir / "diagram.json").write_text(_render_diagram_json(profile), encoding="utf-8")
    (case_dir / "wokwi.toml").write_text(_render_wokwi_toml(profile), encoding="utf-8")
    if target == "esp32s3":
        _write_esp32_partitions(case_dir)
    if metadata is not None:
        (case_dir / "meta.json").write_text(
            json.dumps(dict(metadata), sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
    return case_dir


def _run_pio_build(
    project_dir: Path,
    *,
    pio_cmd: str,
    core_dir: Path,
    jobs: int,
) -> tuple[subprocess.CompletedProcess[str], str]:
    env = dict(os.environ)
    env["PLATFORMIO_CORE_DIR"] = str(core_dir)
    env["PLATFORMIO_DISABLE_PROGRESSBAR"] = "1"
    env["PLATFORMIO_SETTING_ENABLE_TELEMETRY"] = "false"

    proc = subprocess.run(
        [pio_cmd, "run", "-e", "mcu", "-j", str(max(1, int(jobs)))],
        cwd=str(project_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    size_text = ""
    if proc.returncode == 0:
        size_proc = subprocess.run(
            [pio_cmd, "run", "-e", "mcu", "-t", "size"],
            cwd=str(project_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        size_text = size_proc.stdout + "\n" + size_proc.stderr
    return proc, size_text


def build_empty_harness_baseline(
    work_dir: Path,
    *,
    target: str,
    enable_display: bool = True,
    core_dir: Path | None = None,
    jobs: int = 1,
) -> dict[str, int]:
    """编译空骨架基线固件，返回 flash_bytes 与 ram_bytes 供模型净增体积差分。"""
    baseline_dir = Path(work_dir) / "_empty_harness" / target
    cache_file = baseline_dir / "baseline_size.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    pio_cmd = find_pio_command()
    if not pio_cmd:
        raise RuntimeError("PlatformIO command not found")

    materialize_pio_project(
        baseline_dir,
        target=target,
        header_text=EMPTY_CASE_HEADER.format(target=target),
        enable_display=enable_display,
    )
    effective_core = core_dir or Path.home() / ".platformio"
    proc, size_text = _run_pio_build(baseline_dir, pio_cmd=pio_cmd, core_dir=effective_core, jobs=jobs)
    if proc.returncode != 0:
        raise RuntimeError(f"empty harness build failed for {target}:\n{proc.stdout}\n{proc.stderr}")

    metrics = parse_pio_size(proc.stdout + "\n" + proc.stderr + "\n" + size_text, target=target)
    baseline = {
        "flash_bytes": int(metrics.get("flash_bytes", 0)),
        "ram_bytes": int(metrics.get("ram_bytes", 0)),
    }
    cache_file.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    return baseline


def build_case_firmware(
    case_dir: Path,
    payload: CasePayload,
    *,
    target: str,
    enable_display: bool = True,
    build_workspace: Path | None = None,
    empty_baseline: Mapping[str, int] | None = None,
    core_dir: Path | None = None,
    jobs: int = 1,
) -> dict[str, Any]:
    """物化工程、执行（可选共享增量）交叉编译、收集三级 MCU 体积与 FPU 审计。"""
    profile = get_target_profile(target)
    pio_cmd = find_pio_command()
    if not pio_cmd:
        return {"status": "SKIPPED_PIO_UNAVAILABLE", "reason": "PlatformIO command not found"}

    materialize_pio_project(
        case_dir,
        target=target,
        header_text=payload.header_text,
        enable_display=enable_display,
        metadata={
            "case_id": payload.case_id,
            "tag": payload.tag,
            "target": target,
            "representation": payload.representation,
            "payload_bytes": payload.payload_bytes,
            "payload_sha256": payload.payload_sha256,
        },
    )

    effective_core = core_dir or Path.home() / ".platformio"
    if build_workspace is not None:
        ws = Path(build_workspace).resolve()
        if not (ws / "platformio.ini").is_file():
            materialize_pio_project(
                ws,
                target=target,
                header_text=payload.header_text,
                enable_display=enable_display,
            )
        else:
            shutil.copy2(case_dir / "include" / "case_data.h", ws / "include" / "case_data.h")
            shutil.copy2(case_dir / "src" / "main.cpp", ws / "src" / "main.cpp")
            os.utime(ws / "include" / "case_data.h", None)
        compile_dir = ws
    else:
        compile_dir = case_dir

    proc, size_text = _run_pio_build(compile_dir, pio_cmd=pio_cmd, core_dir=effective_core, jobs=jobs)
    build_log = proc.stdout + "\n" + proc.stderr
    (case_dir / "build.log").write_text(build_log, encoding="utf-8", errors="replace")

    if proc.returncode != 0:
        size_report = compute_mcu_size_report(
            payload_bytes=payload.payload_bytes,
            payload_breakdown=payload.payload_breakdown,
            working_ram_bytes=payload.working_ram_bytes,
            size_metrics={},
            target_profile=profile,
        )
        return {"status": "FAILED_BUILD", **size_report}

    (case_dir / "size.log").write_text(size_text, encoding="utf-8", errors="replace")
    pio_build_dir = compile_dir / ".pio" / "build" / "mcu"
    for fname in ("firmware.elf", "firmware.bin", "firmware.uf2", "firmware.map"):
        src = pio_build_dir / fname
        if src.is_file():
            shutil.copy2(src, case_dir / fname)
    if target == "esp32s3":
        _materialize_esp32_flasher_args(pio_build_dir, case_dir)

    size_metrics = parse_pio_size(build_log + "\n" + size_text, target=target)
    elf_path = case_dir / "firmware.elf"
    map_path = case_dir / "firmware.map"
    capability = audit_fpu_capability(case_dir, profile, elf_path, effective_core)
    size_report = compute_mcu_size_report(
        payload_bytes=payload.payload_bytes,
        payload_breakdown=payload.payload_breakdown,
        working_ram_bytes=payload.working_ram_bytes,
        size_metrics=size_metrics,
        target_profile=profile,
        map_path=map_path,
        empty_baseline=empty_baseline,
        capability=capability,
    )
    return {
        "status": size_report["deploy_status"],
        "elf_path": str(elf_path) if elf_path.is_file() else None,
        "bin_path": str(case_dir / "firmware.bin") if (case_dir / "firmware.bin").is_file() else None,
        "map_path": str(map_path) if map_path.is_file() else None,
        "capability": capability,
        **size_report,
    }
