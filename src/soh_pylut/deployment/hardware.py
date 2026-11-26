"""本地实体 RP2040 与 ESP32-S3 (XH-S3E-AI_V1.0) 无人值守自动烧录与串口采集。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

from soh_pylut.deployment.builder import find_pio_command
from soh_pylut.deployment.protocol import SERIAL_PROGRESS_RE, parse_mcu_serial_log
from soh_pylut.deployment.targets import get_target_profile

RP2040_BOOTSEL_VID = "2e8a"
RP2040_BOOTSEL_PID = "0003"


def detect_serial_ports() -> list[str]:
    """扫描当前已连接的 USB CDC / 串口设备路径。"""
    try:
        from serial.tools import list_ports  # type: ignore

        return sorted(p.device for p in list_ports.comports())
    except Exception:
        devs = sorted(str(p) for p in Path("/dev").glob("ttyACM*"))
        devs.extend(sorted(str(p) for p in Path("/dev").glob("ttyUSB*")))
        return devs


def detect_rp2040_bootsel() -> bool:
    """检测 RP2040 是否处于 BOOTSEL 模式（2e8a:0003 或 RPI-RP2 块设备）。"""
    if Path("/dev/disk/by-label/RPI-RP2").exists():
        return True
    usb_root = Path("/sys/bus/usb/devices")
    if usb_root.is_dir():
        for dev in usb_root.iterdir():
            vid_file = dev / "idVendor"
            pid_file = dev / "idProduct"
            if not (vid_file.is_file() and pid_file.is_file()):
                continue
            try:
                vid = vid_file.read_text(encoding="utf-8").strip().lower()
                pid = pid_file.read_text(encoding="utf-8").strip().lower()
            except OSError:
                continue
            if vid == RP2040_BOOTSEL_VID and pid == RP2040_BOOTSEL_PID:
                return True
    return False


def find_picotool_command(core_dir: Path | None = None) -> str | None:
    """查找系统或 PlatformIO 包中的 picotool 可执行文件。"""
    direct = shutil.which("picotool")
    if direct:
        return direct
    pio_core = core_dir or Path.home() / ".platformio"
    packages = pio_core / "packages"
    if packages.is_dir():
        for candidate in (
            packages / "tool-picotool" / "picotool",
            packages / "tool-rp2040tools" / "picotool",
        ):
            if candidate.is_file():
                return str(candidate)
    return None


def _find_rp2040_bootsel_mount() -> Path | None:
    label_link = Path("/dev/disk/by-label/RPI-RP2")
    label_dev = str(label_link.resolve()) if label_link.exists() else None
    proc_mounts = Path("/proc/mounts")
    if proc_mounts.is_file():
        try:
            for line in proc_mounts.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 2:
                    continue
                dev, mnt = parts[0], Path(parts[1].replace("\\040", " "))
                if (label_dev and dev == label_dev) or mnt.name == "RPI-RP2":
                    if mnt.is_dir():
                        return mnt
        except OSError:
            pass
    # Only check shallow mount roots; never rglob /mnt (WSL mounts Windows C:\ at /mnt/c).
    for candidate in (Path("/mnt/RPI-RP2"), Path("/media/RPI-RP2"), Path("/run/media/RPI-RP2")):
        if candidate.is_dir() and (candidate / "INFO_UF2.TXT").is_file():
            return candidate
    return None


def _wait_for_rp2040_bootsel(*, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if detect_rp2040_bootsel():
            return True
        time.sleep(0.2)
    return detect_rp2040_bootsel()


def _send_serial_command(port: str, command: str, *, baud: int = 115200) -> bool:
    try:
        import serial  # type: ignore

        with serial.Serial(port, baudrate=baud, timeout=0.25, write_timeout=1.0) as ser:
            ser.write(f"{command}\n".encode("ascii"))
            ser.flush()
            time.sleep(0.15)
        return True
    except Exception:
        return False


def _trigger_1200bps_touch(port: str) -> bool:
    """通过 1200 baud 串口 touch 触发 RP2040 Arduino USB CDC 自动进入 BOOTSEL。"""
    try:
        import serial  # type: ignore

        ser = serial.Serial(port, baudrate=1200, timeout=0.1)
        try:
            ser.dtr = False
            time.sleep(0.1)
        finally:
            ser.close()
        return True
    except Exception:
        return False


def _enter_rp2040_bootsel(
    port: str | None,
    *,
    baud: int = 115200,
    picotool_cmd: str | None = None,
    timeout_s: float = 10.0,
) -> bool:
    """无人值守将 RP2040 切入 BOOTSEL 模式（串口指令 -> 1200bps touch -> picotool）。"""
    if detect_rp2040_bootsel():
        return True

    active_port = port
    if not active_port:
        ports = detect_serial_ports()
        active_port = ports[0] if ports else None

    if active_port:
        if _send_serial_command(active_port, "BOOTSEL", baud=baud):
            if _wait_for_rp2040_bootsel(timeout_s=min(4.0, timeout_s)):
                return True
        if _trigger_1200bps_touch(active_port):
            if _wait_for_rp2040_bootsel(timeout_s=min(5.0, timeout_s)):
                return True

    if picotool_cmd:
        subprocess.run(
            [picotool_cmd, "reboot", "-u"],
            capture_output=True,
            text=True,
            check=False,
        )
        if _wait_for_rp2040_bootsel(timeout_s=min(4.0, timeout_s)):
            return True

    return detect_rp2040_bootsel()


def _flash_rp2040_firmware(
    cdir: Path,
    *,
    uf2_path: Path,
    pio_cmd: str | None,
    core_dir: Path,
    picotool_cmd: str | None,
) -> tuple[bool, str]:
    """将 RP2040 固件刷入处于 BOOTSEL 的设备（已挂载盘符 -> picotool -> pio upload）。"""
    bootsel_mount = _find_rp2040_bootsel_mount()
    if bootsel_mount is not None and uf2_path.is_file():
        try:
            shutil.copy2(uf2_path, bootsel_mount / "firmware.uf2")
            os.sync()
            time.sleep(1.5)
            return True, f"uf2_mount:{bootsel_mount}"
        except OSError as exc:
            (cdir / "upload.log").write_text(f"uf2 mount copy failed: {exc}\n", encoding="utf-8")

    if picotool_cmd and uf2_path.is_file():
        proc = subprocess.run(
            [picotool_cmd, "load", "-v", "-x", str(uf2_path)],
            cwd=str(cdir),
            capture_output=True,
            text=True,
            check=False,
        )
        (cdir / "upload.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        if proc.returncode == 0:
            time.sleep(1.0)
            return True, "picotool"

    if pio_cmd:
        env = dict(os.environ)
        env["PLATFORMIO_CORE_DIR"] = str(core_dir)
        env["PLATFORMIO_DISABLE_PROGRESSBAR"] = "1"
        proc = subprocess.run(
            [pio_cmd, "run", "-e", "mcu", "-t", "upload"],
            cwd=str(cdir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        (cdir / "upload.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        if proc.returncode == 0:
            time.sleep(1.0)
            return True, "pio_upload"
        return False, f"rp2040 upload failed (pio exit {proc.returncode}); check {cdir / 'upload.log'}"

    return False, "no available RP2040 flash method (no mounted RPI-RP2, picotool, or pio)"


def find_esptool_script(core_dir: Path | None = None) -> str | None:
    """查找 PlatformIO tool-esptoolpy 包中的 esptool.py。"""
    pio_core = core_dir or Path.home() / ".platformio"
    candidate = pio_core / "packages" / "tool-esptoolpy" / "esptool.py"
    if candidate.is_file():
        return str(candidate)
    return shutil.which("esptool.py") or shutil.which("esptool")


def _flash_esp32s3_firmware(
    cdir: Path,
    *,
    port: str,
    pio_cmd: str | None,
    core_dir: Path,
) -> tuple[bool, str]:
    """优先使用 case_dir 中的 flasher_args.json + esptool.py 直刷 ESP32-S3，避免批量模式下重复编译。"""
    flasher_args_path = cdir / "flasher_args.json"
    esptool_cmd = find_esptool_script(core_dir)
    if flasher_args_path.is_file() and esptool_cmd:
        args_data = json.loads(flasher_args_path.read_text(encoding="utf-8"))
        flash_settings = args_data.get("flash_settings", {})
        flash_files = args_data.get("flash_files", {})
        cmd = [sys.executable, esptool_cmd] if esptool_cmd.endswith(".py") else [esptool_cmd]
        cmd.extend([
            "--chip", "esp32s3",
            "--port", port,
            "--baud", "460800",
            "--before", "default_reset",
            "--after", "hard_reset",
            "write_flash", "-z",
            "--flash_mode", str(flash_settings.get("flash_mode", "dio")),
            "--flash_freq", str(flash_settings.get("flash_freq", "80m")),
            "--flash_size", str(flash_settings.get("flash_size", "16MB")),
        ])
        file_pairs = sorted(flash_files.items(), key=lambda kv: int(str(kv[0]), 0))
        if all((cdir / str(fname)).is_file() for _, fname in file_pairs):
            for offset, fname in file_pairs:
                cmd.extend([str(offset), str(cdir / str(fname))])
            proc = subprocess.run(cmd, cwd=str(cdir), capture_output=True, text=True, check=False)
            (cdir / "upload.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
            if proc.returncode == 0:
                time.sleep(1.0)
                return True, "esptool"
            return False, f"esptool exit {proc.returncode}; check {cdir / 'upload.log'}"

    if not pio_cmd:
        return False, "SKIPPED_PIO_UNAVAILABLE"

    env = dict(os.environ)
    env["PLATFORMIO_CORE_DIR"] = str(core_dir)
    env["PLATFORMIO_DISABLE_PROGRESSBAR"] = "1"
    cmd = [pio_cmd, "run", "-e", "mcu", "-t", "upload", "--upload-port", port]
    proc = subprocess.run(cmd, cwd=str(cdir), env=env, capture_output=True, text=True, check=False)
    (cdir / "upload.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode == 0:
        time.sleep(1.0)
        return True, "pio_upload"
    return False, f"pio upload exited {proc.returncode}"


def _wait_for_port(preferred_port: str | None, *, timeout_s: float = 20.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ports = detect_serial_ports()
        chosen: str | None = None
        if preferred_port and preferred_port in ports:
            chosen = preferred_port
        elif ports:
            # USB CDC 重枚举后设备号可能从 ttyACM0 变为 ttyACM1
            chosen = ports[0]
        if chosen and os.access(chosen, os.R_OK | os.W_OK):
            return chosen
        time.sleep(0.25)
    ports = detect_serial_ports()
    if ports:
        raise PermissionError(
            f"serial port {ports[0]} detected but not accessible; check dialout group / udev permissions"
        )
    raise TimeoutError(f"serial port did not reappear within {timeout_s}s (preferred={preferred_port})")


def _capture_serial(
    port: str,
    *,
    baud: int = 115200,
    case_id: str,
    done_marker: str,
    timeout_s: float = 60.0,
    on_progress: Any = None,
) -> str:
    """采集串口日志，支持 SOH_MCU_READY 握手与 DUMP 重放以消除 USB CDC 重枚举竞态。"""
    import serial  # type: ignore

    deadline = time.monotonic() + timeout_s
    lines: list[str] = []
    seen_json = False
    dump_requested = False
    ready_prefix = f"SOH_MCU_READY:{case_id}:"
    opened_at = time.monotonic()

    with serial.Serial(port, baudrate=baud, timeout=0.25, write_timeout=1.0) as ser:
        time.sleep(0.35)
        while time.monotonic() < deadline:
            raw = ser.readline()
            if not raw:
                if not seen_json and not dump_requested and (time.monotonic() - opened_at) >= 2.0:
                    ser.write(b"DUMP\n")
                    ser.flush()
                    dump_requested = True
                continue
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            lines.append(line)
            if on_progress is not None:
                m = SERIAL_PROGRESS_RE.search(line)
                if m:
                    on_progress(m.group(1))
            if "SOH_MCU_PROGRESS:" in line:
                # 只要板子持续上报进度，就顺延空闲超时，避免无 FPU 慢模型被误判超时
                deadline = max(deadline, time.monotonic() + timeout_s)
            if "SOH_MCU_JSON:" in line:
                seen_json = True
            if done_marker in line:
                break
            if ready_prefix in line and not seen_json and not dump_requested:
                ser.write(b"DUMP\n")
                ser.flush()
                dump_requested = True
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
    max_retries: int = 2,
    reboot_bootsel_after: bool = False,
) -> dict[str, Any]:
    """将固件烧录到本地物理开发板并采集串口耗时结果（支持 RP2040 无人值守连刷与 ESP32-S3）。"""
    cdir = Path(case_dir).resolve()
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    case_id = str(meta["case_id"])
    payload_sha = str(meta["payload_sha256"])
    done_marker = f"SOH_MCU_DONE:{case_id}:{payload_sha}"
    effective_core = core_dir or Path.home() / ".platformio"
    pio_cmd = find_pio_command()
    picotool_cmd = find_picotool_command(effective_core) if target == "rp2040" else None

    last_result: dict[str, Any] = {"case_id": case_id, "status": "FAILED_HARDWARE"}
    attempts = max(1, int(max_retries))

    for attempt in range(1, attempts + 1):
        target_port = port
        if upload:
            if target == "rp2040":
                uf2_path = cdir / "firmware.uf2"
                if not uf2_path.is_file():
                    return {
                        "case_id": case_id,
                        "status": "FAILED_NO_FIRMWARE",
                        "reason": f"missing {uf2_path}",
                    }
                if not _enter_rp2040_bootsel(
                    target_port,
                    baud=baud,
                    picotool_cmd=picotool_cmd,
                    timeout_s=10.0,
                ):
                    last_result = {
                        "case_id": case_id,
                        "status": "FAILED_NO_DEVICE",
                        "reason": "RP2040 did not enter BOOTSEL mode (2e8a:0003)",
                        "attempt": attempt,
                    }
                    continue
                ok, method_or_err = _flash_rp2040_firmware(
                    cdir,
                    uf2_path=uf2_path,
                    pio_cmd=pio_cmd,
                    core_dir=effective_core,
                    picotool_cmd=picotool_cmd,
                )
                if not ok:
                    last_result = {
                        "case_id": case_id,
                        "status": "FAILED_UPLOAD",
                        "reason": method_or_err,
                        "attempt": attempt,
                    }
                    continue
            else:
                try:
                    target_port = _wait_for_port(target_port, timeout_s=10.0)
                except Exception as exc:
                    last_result = {
                        "case_id": case_id,
                        "status": "FAILED_NO_DEVICE",
                        "reason": str(exc),
                        "attempt": attempt,
                    }
                    continue
                ok, method_or_err = _flash_esp32s3_firmware(
                    cdir,
                    port=target_port,
                    pio_cmd=pio_cmd,
                    core_dir=effective_core,
                )
                if not ok:
                    if method_or_err == "SKIPPED_PIO_UNAVAILABLE":
                        return {"case_id": case_id, "status": "SKIPPED_PIO_UNAVAILABLE"}
                    last_result = {
                        "case_id": case_id,
                        "status": "FAILED_UPLOAD",
                        "reason": method_or_err,
                        "attempt": attempt,
                    }
                    continue

        try:
            active_port = _wait_for_port(target_port, timeout_s=20.0)
            serial_text = _capture_serial(
                active_port,
                baud=baud,
                case_id=case_id,
                done_marker=done_marker,
                timeout_s=timeout_s,
                on_progress=on_progress,
            )
        except Exception as exc:
            last_result = {
                "case_id": case_id,
                "status": "FAILED_SERIAL",
                "reason": str(exc),
                "attempt": attempt,
            }
            continue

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
            "attempt": attempt,
            "evidence_class": "PHYSICAL_MCU_HARDWARE",
        }
        (cdir / "hardware_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

        if parsed.get("status") == "SUCCESS":
            if target == "rp2040" and reboot_bootsel_after:
                _enter_rp2040_bootsel(active_port, baud=baud, picotool_cmd=picotool_cmd, timeout_s=6.0)
            return result
        last_result = result

    (cdir / "hardware_result.json").write_text(json.dumps(last_result, indent=2) + "\n", encoding="utf-8")
    return last_result
