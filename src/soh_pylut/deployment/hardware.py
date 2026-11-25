"""本地实体 RP2040 与 ESP32-S3 (XH-S3E-AI_V1.0) 自动烧录与串口采集。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

from soh_pylut.deployment.builder import find_pio_command
from soh_pylut.deployment.protocol import SERIAL_PROGRESS_RE, parse_mcu_serial_log
from soh_pylut.deployment.targets import get_target_profile


def detect_serial_ports() -> list[str]:
    """扫描当前已连接的 USB CDC / 串口设备路径。"""
    try:
        from serial.tools import list_ports  # type: ignore

        return sorted(p.device for p in list_ports.comports())
    except Exception:
        devs = sorted(str(p) for p in Path("/dev").glob("ttyACM*"))
        devs.extend(sorted(str(p) for p in Path("/dev").glob("ttyUSB*")))
        return devs


def _find_rp2040_bootsel_mount() -> Path | None:
    for base in (Path("/media"), Path("/run/media"), Path("/mnt")):
        if not base.is_dir():
            continue
        for candidate in base.rglob("RPI-RP2"):
            if candidate.is_dir():
                return candidate
    return None


def _wait_for_port(preferred_port: str | None, *, timeout_s: float = 15.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ports = detect_serial_ports()
        if preferred_port and preferred_port in ports:
            return preferred_port
        if not preferred_port and ports:
            return ports[0]
        if preferred_port and ports:
            # USB CDC 重枚举后设备号可能从 ttyACM0 变为 ttyACM1
            return ports[0]
        time.sleep(0.25)
    raise TimeoutError(f"serial port did not reappear within {timeout_s}s (preferred={preferred_port})")


def _capture_serial(
    port: str,
    *,
    baud: int = 115200,
    done_marker: str,
    timeout_s: float = 60.0,
    on_progress: Any = None,
) -> str:
    import serial  # type: ignore

    deadline = time.monotonic() + timeout_s
    lines: list[str] = []
    with serial.Serial(port, baudrate=baud, timeout=0.25) as ser:
        time.sleep(0.5)
        while time.monotonic() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            lines.append(line)
            if on_progress is not None:
                m = SERIAL_PROGRESS_RE.search(line)
                if m:
                    on_progress(m.group(1))
            if done_marker in line:
                break
    return "\n".join(lines) + "\n"


def upload_and_capture_hardware(
    case_dir: str | Path,
    *,
    target: str,
    port: str | None = None,
    baud: int = 115200,
    timeout_s: float = 60.0,
    repeats: int,
    inner_iters: int,
    input_count: int,
    upload: bool = True,
    core_dir: Path | None = None,
    tolerance: float = 5e-3,
    on_progress: Any = None,
) -> dict[str, Any]:
    """将固件烧录到本地物理开发板并采集串口耗时结果（支持 RP2040 与 ESP32-S3）。"""
    cdir = Path(case_dir).resolve()
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    case_id = str(meta["case_id"])
    payload_sha = str(meta["payload_sha256"])
    done_marker = f"SOH_MCU_DONE:{case_id}:{payload_sha}"

    target_port = port
    if upload:
        pio_cmd = find_pio_command()
        if not pio_cmd:
            return {"case_id": case_id, "status": "SKIPPED_PIO_UNAVAILABLE"}

        uf2_path = cdir / "firmware.uf2"
        bootsel_mount = _find_rp2040_bootsel_mount() if target == "rp2040" else None
        if bootsel_mount is not None and uf2_path.is_file():
            shutil.copy2(uf2_path, bootsel_mount / "firmware.uf2")
            time.sleep(1.5)
        else:
            if not target_port:
                ports = detect_serial_ports()
                if not ports:
                    return {
                        "case_id": case_id,
                        "status": "FAILED_NO_DEVICE",
                        "reason": "no serial port detected for hardware upload",
                    }
                target_port = ports[0]
            env = dict(os.environ)
            env["PLATFORMIO_CORE_DIR"] = str(core_dir or Path.home() / ".platformio")
            env["PLATFORMIO_DISABLE_PROGRESSBAR"] = "1"
            cmd = [pio_cmd, "run", "-e", "mcu", "-t", "upload", "--upload-port", target_port]
            proc = subprocess.run(cmd, cwd=str(cdir), env=env, capture_output=True, text=True, check=False)
            (cdir / "upload.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
            if proc.returncode != 0:
                return {
                    "case_id": case_id,
                    "status": "FAILED_UPLOAD",
                    "reason": f"pio upload exited {proc.returncode}",
                }

    active_port = _wait_for_port(target_port, timeout_s=15.0)
    serial_text = _capture_serial(
        active_port,
        baud=baud,
        done_marker=done_marker,
        timeout_s=timeout_s,
        on_progress=on_progress,
    )
    serial_log = cdir / "hardware_serial.log"
    serial_log.write_text(serial_text, encoding="utf-8")

    parsed = parse_mcu_serial_log(
        serial_text,
        expected_case_id=case_id,
        expected_payload_sha256=payload_sha,
        expected_target=target,
        expected_repeats=repeats,
        expected_inner_iters=inner_iters,
        expected_input_count=input_count,
        tolerance=tolerance,
    )
    profile = get_target_profile(target)
    result = {
        **parsed,
        "case_id": case_id,
        "target": target,
        "port": active_port,
        "clock_hz": profile["clock_hz"],
        "evidence_class": "PHYSICAL_MCU_HARDWARE",
    }
    (cdir / "hardware_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
