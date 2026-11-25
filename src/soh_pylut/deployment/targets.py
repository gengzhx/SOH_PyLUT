"""RP2040 与 ESP32-S3 (XH-S3E-AI_V1.0) 目标硬件规格与默认引脚定义。"""

from __future__ import annotations

from typing import Any

TARGETS: dict[str, dict[str, Any]] = {
    "rp2040": {
        "target": "rp2040",
        "platform": "raspberrypi",
        "board": "pico",
        "framework": "arduino",
        "part_type": "wokwi-pi-pico",
        "part_id": "pico",
        "clock_hz": 133_000_000,
        "clock_profile": "133MHz",
        "flash_capacity_bytes": 2 * 1024 * 1024,
        "ram_capacity_bytes": 264 * 1024,
        "reserved_stack_bytes": 4096,
        "has_fpu": False,
        "official_isa": "ARM Cortex-M0+ / ARMv6-M; no hardware FPU",
        "objdump_candidates": ["arm-none-eabi-objdump"],
        "readelf_candidates": ["arm-none-eabi-readelf", "readelf"],
        "display_driver": "st7789",
        "display_macro": "SOH_DISPLAY_ST7789",
        "display_pins": {
            "mosi": 11,
            "sck": 10,
            "cs": 9,
            "dc": 8,
            "rst": 12,
            "bl": 13,
        },
        "firmware_file": "firmware.elf",
        "elf_file": "firmware.elf",
    },
    "esp32s3": {
        "target": "esp32s3",
        "platform": "espressif32",
        "board": "esp32-s3-devkitc-1",
        "framework": "arduino",
        "part_type": "board-esp32-s3-devkitc-1",
        "part_id": "esp32s3",
        "clock_hz": 240_000_000,
        "clock_profile": "240MHz",
        "flash_capacity_bytes": 16 * 1024 * 1024,
        "ram_capacity_bytes": 320 * 1024,
        "reserved_stack_bytes": 4096,
        "has_fpu": True,
        "official_isa": "Xtensa LX7; single-precision FPU",
        "objdump_candidates": ["xtensa-esp32s3-elf-objdump", "xtensa-esp32-elf-objdump"],
        "readelf_candidates": ["xtensa-esp32s3-elf-readelf", "readelf"],
        "display_driver": "ssd1306",
        "display_macro": "SOH_DISPLAY_SSD1306",
        "display_pins": {
            "sda": 41,
            "scl": 42,
            "addr": "0x3C",
            "mirror_x": True,
            "mirror_y": True,
        },
        "firmware_file": "flasher_args.json",
        "elf_file": "firmware.elf",
    },
}


def get_target_profile(target: str) -> dict[str, Any]:
    if target not in TARGETS:
        raise ValueError(f"unsupported MCU target {target!r}; expected one of {sorted(TARGETS)}")
    return dict(TARGETS[target])
