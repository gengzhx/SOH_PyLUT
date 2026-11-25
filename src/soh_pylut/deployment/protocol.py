"""MCU 与宿主机共用的单次推理计时统计与串口协议解析。"""

from __future__ import annotations

import json
import math
import re
from statistics import mean, median, stdev
from typing import Any, Mapping, Sequence

import numpy as np

SERIAL_JSON_RE = re.compile(r"SOH_MCU_JSON:(\{[^\r\n]*\})")
SERIAL_PROGRESS_RE = re.compile(r"SOH_MCU_PROGRESS:([^\r\n]+)")


def summarize_latency_us(
    raw_total_us: Sequence[float | int],
    *,
    inner_iters: int,
    input_count: int,
) -> dict[str, Any]:
    """将每轮总耗时数组换算为单样本单次推理统计量（us 与 SPS）。"""
    denominator = int(inner_iters) * int(input_count)
    if denominator <= 0:
        raise ValueError("inner_iters * input_count must be positive")
    if not raw_total_us:
        raise ValueError("raw_total_us must be non-empty")

    per_sample = [float(val) / denominator for val in raw_total_us]
    if any(not math.isfinite(val) or val <= 0.0 for val in per_sample):
        raise ValueError(f"invalid timing samples: {per_sample}")

    med = float(median(per_sample))
    avg = float(mean(per_sample))
    sd = float(stdev(per_sample)) if len(per_sample) > 1 else 0.0
    p95 = float(np.percentile(np.asarray(per_sample, dtype=np.float64), 95.0))
    return {
        "raw_total_us": [float(val) for val in raw_total_us],
        "per_sample_us": per_sample,
        "latency_median_us": med,
        "latency_mean_us": avg,
        "latency_std_us": sd,
        "latency_p95_us": p95,
        "latency_min_us": float(min(per_sample)),
        "latency_max_us": float(max(per_sample)),
        "throughput_sps": 1_000_000.0 / med if med > 0.0 else 0.0,
    }


def parse_mcu_serial_log(
    text: str,
    *,
    expected_case_id: str,
    expected_payload_sha256: str,
    expected_target: str,
    expected_repeats: int,
    expected_inner_iters: int,
    expected_input_count: int,
    tolerance: float = 5e-3,
) -> dict[str, Any]:
    """校验并解析 MCU 串口输出的 SOH_MCU_JSON 与 SOH_MCU_DONE 标记。"""
    matches = SERIAL_JSON_RE.findall(text)
    done_marker = f"SOH_MCU_DONE:{expected_case_id}:{expected_payload_sha256}"
    if len(matches) != 1 or text.count(done_marker) != 1:
        return {
            "status": "FAILED_SERIAL",
            "reason": "unique_json_or_done_marker_missing",
        }

    try:
        payload: dict[str, Any] = json.loads(matches[0])
    except json.JSONDecodeError:
        return {"status": "FAILED_SERIAL", "reason": "invalid_json_payload"}

    if (
        payload.get("schema_version") != "soh-mcu-serial-v1"
        or payload.get("case_id") != expected_case_id
        or payload.get("target") != expected_target
    ):
        return {"status": "FAILED_SERIAL", "reason": "serial_identity_mismatch"}

    raw = payload.get("raw_total_us")
    if (
        not isinstance(raw, list)
        or len(raw) != expected_repeats
        or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in raw)
    ):
        return {"status": "FAILED_SERIAL", "reason": "invalid_raw_total_us"}

    stats = summarize_latency_us(
        raw,
        inner_iters=expected_inner_iters,
        input_count=expected_input_count,
    )
    max_abs = float(payload.get("expected_max_abs", math.inf))
    overflow_count = int(payload.get("overflow_count", -1))
    nonfinite_count = int(payload.get("nonfinite_count", -1))
    valid = (
        math.isfinite(max_abs)
        and max_abs <= tolerance
        and overflow_count == 0
        and nonfinite_count == 0
    )
    return {
        **payload,
        **stats,
        "status": "SUCCESS" if valid else "FAILED_CORRECTNESS",
    }
