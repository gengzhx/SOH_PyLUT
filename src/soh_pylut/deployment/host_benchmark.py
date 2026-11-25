"""宿主机端（g++ 原生 C++ 与 PyTorch CPU）数值一致性核验与单次推理测速。"""

from __future__ import annotations

import gc
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np
import torch

from soh_pylut.deployment.codegen import CasePayload
from soh_pylut.deployment.loader import LoadedSolution
from soh_pylut.deployment.protocol import summarize_latency_us

HOST_CPP_SOURCE = r"""#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include "case_data.h"

static volatile float soh_host_sink = 0.0f;

int main() {
  float out[1] = {0.0f};
  float trace[SOH_LAYER_COUNT][SOH_MAX_WIDTH] = {{0.0f}};
  uint32_t clamp_count = 0;
  uint32_t overflow_count = 0;

  for (int row = 0; row < SOH_INPUT_COUNT; ++row) {
    soh_model_forward_trace(SOH_INPUTS + row * SOH_INPUT_DIM, out, trace, &clamp_count, &overflow_count);
    std::printf("ROW %d %.9g %u %u\n", row, out[0], clamp_count, overflow_count);
    for (int l = 0; l < SOH_LAYER_COUNT; ++l) {
      std::printf("L %d %d", row, l);
      const int width = SOH_LAYER_WIDTHS[l];
      for (int j = 0; j < width; ++j) {
        std::printf(" %.9g", trace[l][j]);
      }
      std::printf("\n");
    }
  }

  for (int w = 0; w < SOH_WARMUP; ++w) {
    for (int row = 0; row < SOH_INPUT_COUNT; ++row) {
      soh_model_forward(SOH_INPUTS + row * SOH_INPUT_DIM, out, &clamp_count, &overflow_count);
    }
  }

  std::printf("TIMING");
  for (int rep = 0; rep < SOH_REPEATS; ++rep) {
    const auto begin = std::chrono::steady_clock::now();
    for (int inner = 0; inner < SOH_INNER; ++inner) {
      for (int row = 0; row < SOH_INPUT_COUNT; ++row) {
        soh_model_forward(SOH_INPUTS + row * SOH_INPUT_DIM, out, &clamp_count, &overflow_count);
        soh_host_sink += out[0];
      }
    }
    const auto end = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(end - begin).count();
    std::printf(" %.6f", us);
  }
  std::printf("\nSINK %.9g\n", soh_host_sink);
  return 0;
}
"""


def run_host_benchmark(
    payload: CasePayload,
    work_dir: str | Path,
    *,
    warmup_iters: int = 2,
    repeats: int = 5,
    inner_iters: int = 4,
    tolerance: float = 5e-3,
    compiler: str | None = None,
) -> dict[str, Any]:
    """用 g++ 编译 case_data.h，执行逐层数值一致性门禁并统计宿主机 C++ 单次耗时。"""
    target_dir = Path(work_dir).resolve()
    (target_dir / "include").mkdir(parents=True, exist_ok=True)
    (target_dir / "include" / "case_data.h").write_text(payload.header_text, encoding="utf-8")
    host_cpp = target_dir / "host_bench.cpp"
    host_cpp.write_text(HOST_CPP_SOURCE, encoding="utf-8")
    exe = target_dir / "host_bench"

    cxx = compiler or shutil.which("g++") or "g++"
    compile_cmd = [
        cxx,
        "-std=c++17",
        "-O3",
        "-fno-fast-math",
        "-I",
        str(target_dir / "include"),
        str(host_cpp),
        "-o",
        str(exe),
        "-lm",
    ]
    build = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    if build.returncode != 0:
        return {
            "status": "FAILED_HOST_BUILD",
            "compiler": cxx,
            "returncode": build.returncode,
            "stderr": build.stderr[-2000:],
        }

    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    if run.returncode != 0:
        return {
            "status": "FAILED_HOST_RUN",
            "compiler": cxx,
            "returncode": run.returncode,
            "stderr": run.stderr[-2000:],
        }

    observed_traces: dict[tuple[int, int], np.ndarray] = {}
    finals: dict[int, float] = {}
    clamp_count = 0
    overflow_count = 0
    raw_us: list[float] = []

    for line in run.stdout.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "ROW":
            finals[int(fields[1])] = float(fields[2])
            clamp_count = int(fields[3])
            overflow_count = int(fields[4])
        elif fields[0] == "L":
            observed_traces[(int(fields[1]), int(fields[2]))] = np.asarray(
                [float(v) for v in fields[3:]], dtype=np.float32
            )
        elif fields[0] == "TIMING":
            raw_us = [float(v) for v in fields[1:]]

    layer_errors: list[float] = []
    for layer_idx, expected in enumerate(payload.expected_traces):
        for row_idx in range(expected.shape[0]):
            actual = observed_traces.get((row_idx, layer_idx))
            if actual is None or actual.shape != expected[row_idx].shape:
                layer_errors.append(float("inf"))
            else:
                layer_errors.append(float(np.max(np.abs(actual - expected[row_idx]))))

    final_errors = [
        abs(finals.get(row_idx, float("inf")) - float(payload.expected_outputs[row_idx, 0]))
        for row_idx in range(payload.expected_outputs.shape[0])
    ]
    layer_max_abs = max(layer_errors)
    final_max_abs = max(final_errors)
    parity_ok = (
        overflow_count == 0
        and len(raw_us) == repeats
        and layer_max_abs <= tolerance
        and final_max_abs <= tolerance
    )

    stats = summarize_latency_us(
        raw_us,
        inner_iters=inner_iters,
        input_count=int(payload.inputs.shape[0]),
    )
    return {
        "status": "PASS" if parity_ok else "FAILED_HOST_PARITY",
        "compiler": cxx,
        "layer_max_abs": layer_max_abs,
        "final_max_abs": final_max_abs,
        "tolerance": tolerance,
        "clamp_count": clamp_count,
        "overflow_count": overflow_count,
        **stats,
    }


def benchmark_pytorch_cpu(
    loaded: LoadedSolution,
    inputs: np.ndarray,
    *,
    warmup_iters: int = 2,
    repeats: int = 5,
    inner_iters: int = 4,
    num_threads: int = 1,
) -> dict[str, Any]:
    """在固定 CPU 线程数下测量 PyTorch 解网络单样本推理耗时（us）。"""
    prev_threads = torch.get_num_threads()
    gc_was_enabled = gc.isenabled()
    tensor_x = torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32))
    rows = [tensor_x[i : i + 1] for i in range(tensor_x.shape[0])]

    torch.set_num_threads(num_threads)
    gc.disable()
    try:
        with torch.inference_mode():
            for _ in range(warmup_iters):
                for row in rows:
                    _ = loaded.solution(row)
            raw_us: list[float] = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                for _ in range(inner_iters):
                    for row in rows:
                        _ = loaded.solution(row)
                elapsed_ns = time.perf_counter_ns() - start
                raw_us.append(elapsed_ns / 1000.0)
    finally:
        if gc_was_enabled:
            gc.enable()
        torch.set_num_threads(prev_threads)

    stats = summarize_latency_us(raw_us, inner_iters=inner_iters, input_count=len(rows))
    return {"status": "PASS", "torch_num_threads": num_threads, **stats}
