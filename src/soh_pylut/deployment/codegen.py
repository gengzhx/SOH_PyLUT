"""四类 SOH 解网络的 C 代码生成、B4 nibble 打包与纯模型 payload_bytes 统计。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np
import torch

from soh_pylut.deployment.loader import LoadedSolution
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.layers.bspline_kan import BSplineKAN
from soh_pylut.modeling.lut_pikan import LUTKAN


@dataclass(frozen=True)
class CasePayload:
    """单个部署用例的 C 头文件内容、纯模型字节核算及校验期望。"""

    case_id: str
    tag: str
    representation: str
    payload_bytes: int
    payload_breakdown: dict[str, int]
    working_ram_bytes: int
    payload_sha256: str
    header_text: str
    inputs: np.ndarray
    expected_outputs: np.ndarray
    expected_traces: list[np.ndarray]
    layer_meta: list[dict[str, Any]]


def canonical_sha256(value: Any) -> str:
    rendered = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _array_sha(value: np.ndarray) -> str:
    arr = np.ascontiguousarray(value)
    return canonical_sha256(
        {"shape": list(arr.shape), "dtype": str(arr.dtype), "bytes": arr.tobytes().hex()}
    )


def pack_signed_nibbles(codes: np.ndarray) -> np.ndarray:
    """将 [-8, 7] 有符号 4-bit 整数两两打包进 uint8_t（低 nibble 在前）。"""
    value = np.asarray(codes, dtype=np.int8).reshape(-1)
    if np.any(value < -8) or np.any(value > 7):
        raise ValueError("B4 code is outside signed nibble bounds [-8, 7]")
    unsigned = np.bitwise_and(value.astype(np.int16), 0xF).astype(np.uint8)
    packed = np.zeros((len(unsigned) + 1) // 2, dtype=np.uint8)
    packed[:] = unsigned[0::2]
    packed[: len(unsigned[1::2])] |= unsigned[1::2] << 4
    return packed


def unpack_signed_nibbles(packed: np.ndarray, count: int) -> np.ndarray:
    """将打包的 uint8_t 解包回长度为 count 的 int8_t 编码数组。"""
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1)
    out = np.empty(count, dtype=np.int8)
    even = (raw & 0x0F).astype(np.int16)
    even = np.where(even >= 8, even - 16, even).astype(np.int8)
    odd = ((raw >> 4) & 0x0F).astype(np.int16)
    odd = np.where(odd >= 8, odd - 16, odd).astype(np.int8)
    out[0::2] = even[: len(out[0::2])]
    if count > 1:
        out[1::2] = odd[: len(out[1::2])]
    return out


def _f32(value: float) -> str:
    if not math.isfinite(float(value)):
        raise ValueError("non-finite value in C payload")
    text = f"{float(np.float32(value)):.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text + "f"


def _c_array(name: str, values: np.ndarray, ctype: str, *, section: str | None = None) -> str:
    arr = np.ascontiguousarray(values).reshape(-1)
    rendered = [_f32(float(item)) if ctype == "float" else str(int(item)) for item in arr]
    lines = [", ".join(rendered[offset : offset + 12]) for offset in range(0, len(rendered), 12)]
    body = ",\n  ".join(lines)
    attr = f'__attribute__((section("{section}"), used))' if section else "__attribute__((used))"
    return f"static const {ctype} {name}[{len(rendered)}] {attr} = {{\n  {body}\n}};\n"


def choose_in_domain_inputs(
    loaded: LoadedSolution,
    *,
    count: int = 8,
    seed: int = 42,
) -> np.ndarray:
    """生成严格落在第一层有效输入域内且无越界/溢出的确定性测试向量。"""
    rng = np.random.default_rng(seed)
    sol = loaded.solution
    if isinstance(sol, LUTKAN):
        lo = sol.layers[0].lower.detach().cpu().numpy().astype(np.float32)
        hi = sol.layers[0].upper.detach().cpu().numpy().astype(np.float32)
        span = hi - lo
        candidates = rng.uniform(
            lo + 0.1 * span, hi - 0.1 * span, size=(max(count * 128, 512), lo.size)
        ).astype(np.float32)
        candidates[0] = (lo + hi) * np.float32(0.5)
        valid: list[np.ndarray] = []
        for row in candidates:
            x = row.reshape(1, -1)
            try:
                if sol.bitwidth is not None:
                    sol.integer_oracle(x)
                else:
                    with torch.inference_mode():
                        out = sol(torch.from_numpy(x))
                        if not bool(torch.isfinite(out).all()):
                            continue
                valid.append(row)
                if len(valid) >= count:
                    break
            except Exception:
                continue
        if len(valid) < count:
            raise ValueError(f"only {len(valid)} valid in-domain inputs found for {loaded.tag}")
        return np.ascontiguousarray(np.stack(valid), dtype=np.float32)

    in_dim = loaded.widths[0]
    return rng.uniform(-0.8, 0.8, size=(count, in_dim)).astype(np.float32)


def compute_reference_traces(
    loaded: LoadedSolution,
    inputs: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """计算每层与最终输出的参考值（量化 LUT 用 integer_oracle，其余用 float32 前向）。"""
    sol = loaded.solution
    x_np = np.ascontiguousarray(inputs, dtype=np.float32)
    traces: list[np.ndarray] = []
    if isinstance(sol, LUTKAN) and sol.bitwidth is not None:
        current = x_np
        for layer in sol.layers:
            current = layer.integer_oracle(current)
            traces.append(current.astype(np.float32, copy=True))
        return traces[-1], traces

    current_t = torch.from_numpy(x_np)
    with torch.inference_mode():
        for layer in sol.layers:
            current_t = layer(current_t)
            traces.append(current_t.detach().cpu().numpy().astype(np.float32, copy=True))
    return traces[-1], traces


def _extract_layers_and_payload(
    loaded: LoadedSolution,
) -> tuple[list[dict[str, Any]], dict[str, int], int, str]:
    """原样提取四类模型部署数组并统计纯模型 payload_bytes。"""
    sol = loaded.solution
    layers: list[dict[str, Any]] = []
    breakdown = {
        "table_or_weight_bytes": 0,
        "graph_index_bytes": 0,
        "domain_bytes": 0,
        "scale_bytes": 0,
        "grid_bytes": 0,
    }
    hash_items: list[dict[str, str]] = []

    if isinstance(sol, BSplineKAN):
        max_width = max(loaded.widths)
        working_ram = max_width * 4 * 2 + max_width * 12 * 4
        for idx, layer in enumerate(sol.layers):
            base = layer.base_weight.detach().cpu().numpy().astype(np.float32)
            spline = layer.spline_weight.detach().cpu().numpy().astype(np.float32)
            scaler = (
                layer.spline_scaler.detach().cpu().numpy().astype(np.float32)
                if layer.enable_standalone_scale_spline
                else np.full_like(base, float(layer.scale_spline), dtype=np.float32)
            )
            grid = layer.grid.detach().cpu().numpy().astype(np.float32)
            row = {
                "in_features": int(layer.in_features),
                "out_features": int(layer.out_features),
                "knot_count": int(grid.shape[1]),
                "spline_order": int(layer.spline_order),
                "basis_count": int(spline.shape[2]),
                "base": base,
                "spline": spline,
                "scaler": scaler,
                "grid": grid,
            }
            breakdown["table_or_weight_bytes"] += int(base.nbytes + spline.nbytes + scaler.nbytes)
            breakdown["grid_bytes"] += int(grid.nbytes)
            hash_items.append({k: _array_sha(row[k]) for k in ("base", "spline", "scaler", "grid")})
            layers.append(row)

    elif isinstance(sol, CompactKAN):
        max_width = max(loaded.widths)
        working_ram = max_width * 4 * 2 + 12 * 4
        for idx, layer in enumerate(sol.layers):
            src = layer.graph.active_src.detach().cpu().numpy().astype(np.uint8)
            offsets = layer.graph.offsets.detach().cpu().numpy().astype(np.uint16)
            grid = layer.grid.detach().cpu().numpy().astype(np.float32)
            breakdown["graph_index_bytes"] += int(src.nbytes + offsets.nbytes)
            breakdown["grid_bytes"] += int(grid.nbytes)

            if sol.bitwidth is None:
                base = layer.base_weight.detach().cpu().numpy().astype(np.float32)
                spline = layer.spline_weight.detach().cpu().numpy().astype(np.float32)
                scaler = layer.spline_scaler.detach().cpu().numpy().astype(np.float32)
                row = {
                    "in_features": int(layer.in_features),
                    "out_features": int(layer.out_features),
                    "knot_count": int(grid.shape[1]),
                    "spline_order": int(layer.spline_order),
                    "basis_count": int(spline.shape[1]),
                    "src": src,
                    "offsets": offsets,
                    "base": base,
                    "spline": spline,
                    "scaler": scaler,
                    "grid": grid,
                }
                breakdown["table_or_weight_bytes"] += int(base.nbytes + spline.nbytes + scaler.nbytes)
                hash_items.append(
                    {k: _array_sha(row[k]) for k in ("src", "offsets", "base", "spline", "scaler", "grid")}
                )
            else:
                codes = layer.hard_codes().detach().cpu().numpy()
                scale = layer.scale.detach().cpu().numpy().astype(np.float32)
                if sol.bitwidth == 4:
                    stored = pack_signed_nibbles(codes)
                    ctype = "uint8_t"
                elif sol.bitwidth == 8:
                    stored = codes.astype(np.int8, copy=False).reshape(-1)
                    ctype = "int8_t"
                else:
                    stored = codes.astype(np.int16, copy=False).reshape(-1)
                    ctype = "int16_t"
                basis_count = int(layer.grid_size + layer.spline_order)
                row = {
                    "in_features": int(layer.in_features),
                    "out_features": int(layer.out_features),
                    "knot_count": int(grid.shape[1]),
                    "spline_order": int(layer.spline_order),
                    "basis_count": basis_count,
                    "bitwidth": int(sol.bitwidth),
                    "src": src,
                    "offsets": offsets,
                    "scale": scale,
                    "codes": np.ascontiguousarray(stored),
                    "code_ctype": ctype,
                    "grid": grid,
                }
                breakdown["table_or_weight_bytes"] += int(stored.nbytes)
                breakdown["scale_bytes"] += int(scale.nbytes)
                hash_items.append(
                    {
                        k: _array_sha(np.asarray(row[k]))
                        for k in ("src", "offsets", "scale", "codes", "grid")
                    }
                )
            layers.append(row)

    else:
        assert isinstance(sol, LUTKAN)
        max_width = max(loaded.widths)
        working_ram = max_width * 4 * 2
        for idx, layer in enumerate(sol.layers):
            src = layer.graph.active_src.detach().cpu().numpy().astype(np.uint8)
            offsets = layer.graph.offsets.detach().cpu().numpy().astype(np.uint16)
            lower = layer.lower.detach().cpu().numpy().astype(np.float32)
            upper = layer.upper.detach().cpu().numpy().astype(np.float32)
            breakdown["graph_index_bytes"] += int(src.nbytes + offsets.nbytes)
            breakdown["domain_bytes"] += int(lower.nbytes + upper.nbytes)

            if sol.bitwidth is None:
                table = layer.table.detach().cpu().numpy().astype(np.float32)
                row = {
                    "in_features": int(layer.graph.in_features),
                    "out_features": int(layer.graph.out_features),
                    "resolution": int(layer.resolution),
                    "src": src,
                    "offsets": offsets,
                    "lower": lower,
                    "upper": upper,
                    "table": table,
                }
                breakdown["table_or_weight_bytes"] += int(table.nbytes)
                hash_items.append(
                    {k: _array_sha(row[k]) for k in ("src", "offsets", "lower", "upper", "table")}
                )
            else:
                codes = layer.hard_codes().detach().cpu().numpy()
                scale = layer.scale.detach().cpu().numpy().astype(np.float32)
                if sol.bitwidth == 4:
                    stored = pack_signed_nibbles(codes)
                    ctype = "uint8_t"
                elif sol.bitwidth == 8:
                    stored = codes.astype(np.int8, copy=False).reshape(-1)
                    ctype = "int8_t"
                else:
                    stored = codes.astype(np.int16, copy=False).reshape(-1)
                    ctype = "int16_t"
                row = {
                    "in_features": int(layer.graph.in_features),
                    "out_features": int(layer.graph.out_features),
                    "resolution": int(layer.resolution),
                    "bitwidth": int(sol.bitwidth),
                    "src": src,
                    "offsets": offsets,
                    "lower": lower,
                    "upper": upper,
                    "scale": scale,
                    "codes": np.ascontiguousarray(stored),
                    "code_ctype": ctype,
                }
                breakdown["table_or_weight_bytes"] += int(stored.nbytes)
                breakdown["scale_bytes"] += int(scale.nbytes)
                hash_items.append(
                    {
                        k: _array_sha(np.asarray(row[k]))
                        for k in ("src", "offsets", "lower", "upper", "scale", "codes")
                    }
                )
            layers.append(row)

    payload_sha = canonical_sha256(
        {"representation": loaded.representation, "widths": list(loaded.widths), "layers": hash_items}
    )
    return layers, breakdown, working_ram, payload_sha


def _render_dense_layer(index: int, row: Mapping[str, Any], sec: str) -> str:
    p = f"SOH_L{index}"
    arrays = "".join((
        _c_array(f"{p}_BASE", row["base"], "float", section=sec),
        _c_array(f"{p}_SPLINE", row["spline"], "float", section=sec),
        _c_array(f"{p}_SCALER", row["scaler"], "float", section=sec),
        _c_array(f"{p}_GRID", row["grid"], "float", section=sec),
    ))
    in_f, out_f = row["in_features"], row["out_features"]
    knots, order, basis_n = row["knot_count"], row["spline_order"], row["basis_count"]
    return arrays + f"""
static void soh_layer_{index}(const float* x, float* y, uint32_t*, uint32_t*) {{
  for (int o = 0; o < {out_f}; ++o) {{
    float acc = 0.0f;
    for (int i = 0; i < {in_f}; ++i) {{
      const float xv = x[i];
      float basis[{knots}] = {{0.0f}};
      const float* g = &{p}_GRID[i * {knots}];
      for (int k = 0; k < {knots - 1}; ++k) {{
        basis[k] = (xv >= g[k] && xv < g[k + 1]) ? 1.0f : 0.0f;
      }}
      for (int ord = 1; ord <= {order}; ++ord) {{
        const int n = {knots - 1} - ord;
        for (int k = 0; k < n; ++k) {{
          const float dl = g[k + ord] - g[k];
          const float dr = g[k + ord + 1] - g[k + 1];
          const float l = dl > 1e-10f ? (xv - g[k]) / dl * basis[k] : 0.0f;
          const float r = dr > 1e-10f ? (g[k + ord + 1] - xv) / dr * basis[k + 1] : 0.0f;
          basis[k] = l + r;
        }}
      }}
      const int edge = o * {in_f} + i;
      float v = {p}_BASE[edge] * (xv / (1.0f + expf(-xv)));
      const float scaler = {p}_SCALER[edge];
      const float* sp = &{p}_SPLINE[edge * {basis_n}];
      for (int k = 0; k < {basis_n}; ++k) {{
        v += sp[k] * scaler * basis[k];
      }}
      acc += v;
    }}
    y[o] = acc;
  }}
}}
"""


def _render_compact_layer(index: int, row: Mapping[str, Any], sec: str) -> str:
    p = f"SOH_L{index}"
    arrays = "".join((
        _c_array(f"{p}_SRC", row["src"], "uint8_t", section=sec),
        _c_array(f"{p}_OFF", row["offsets"], "uint16_t", section=sec),
        _c_array(f"{p}_BASE", row["base"], "float", section=sec),
        _c_array(f"{p}_SPLINE", row["spline"], "float", section=sec),
        _c_array(f"{p}_SCALER", row["scaler"], "float", section=sec),
        _c_array(f"{p}_GRID", row["grid"], "float", section=sec),
    ))
    out_f = row["out_features"]
    knots, order, basis_n = row["knot_count"], row["spline_order"], row["basis_count"]
    return arrays + f"""
static void soh_layer_{index}(const float* x, float* y, uint32_t*, uint32_t*) {{
  for (uint32_t d = 0; d < {out_f}; ++d) {{
    float acc = 0.0f;
    for (uint32_t e = {p}_OFF[d]; e < {p}_OFF[d + 1]; ++e) {{
      const uint32_t s = {p}_SRC[e];
      const float xv = x[s];
      float basis[{knots}] = {{0.0f}};
      const float* g = &{p}_GRID[s * {knots}];
      for (int k = 0; k < {knots - 1}; ++k) {{
        basis[k] = (xv >= g[k] && xv < g[k + 1]) ? 1.0f : 0.0f;
      }}
      for (int ord = 1; ord <= {order}; ++ord) {{
        const int n = {knots - 1} - ord;
        for (int k = 0; k < n; ++k) {{
          const float dl = g[k + ord] - g[k];
          const float dr = g[k + ord + 1] - g[k + 1];
          const float l = dl > 1e-10f ? (xv - g[k]) / dl * basis[k] : 0.0f;
          const float r = dr > 1e-10f ? (g[k + ord + 1] - xv) / dr * basis[k + 1] : 0.0f;
          basis[k] = l + r;
        }}
      }}
      float v = {p}_BASE[e] * (xv / (1.0f + expf(-xv)));
      const float scaler = {p}_SCALER[e];
      const float* sp = &{p}_SPLINE[e * {basis_n}];
      for (int k = 0; k < {basis_n}; ++k) {{
        v += sp[k] * scaler * basis[k];
      }}
      acc += v;
    }}
    y[d] = acc;
  }}
}}
"""


def _render_quant_compact_layer(index: int, row: Mapping[str, Any], sec: str) -> str:
    p = f"SOH_L{index}"
    arrays = "".join((
        _c_array(f"{p}_SRC", row["src"], "uint8_t", section=sec),
        _c_array(f"{p}_OFF", row["offsets"], "uint16_t", section=sec),
        _c_array(f"{p}_SCALE", row["scale"], "float", section=sec),
        _c_array(f"{p}_CODE", row["codes"], str(row["code_ctype"]), section=sec),
        _c_array(f"{p}_GRID", row["grid"], "float", section=sec),
    ))
    bits, out_f = row["bitwidth"], row["out_features"]
    knots, order, basis_n = row["knot_count"], row["spline_order"], row["basis_count"]
    stride = 1 + basis_n
    if bits == 4:
        getter = f"uint8_t n = {p}_CODE[i >> 1]; int32_t q = (i & 1) ? (n >> 4) : (n & 15); return q >= 8 ? q - 16 : q;"
    else:
        getter = f"return (int32_t){p}_CODE[i];"
    return arrays + f"""
static inline int32_t soh_code_{index}(uint32_t i) {{ {getter} }}
static void soh_layer_{index}(const float* x, float* y, uint32_t*, uint32_t*) {{
  for (uint32_t d = 0; d < {out_f}; ++d) {{
    const float scale_d = {p}_SCALE[d];
    float acc = 0.0f;
    for (uint32_t e = {p}_OFF[d]; e < {p}_OFF[d + 1]; ++e) {{
      const uint32_t s = {p}_SRC[e];
      const float xv = x[s];
      float basis[{knots}] = {{0.0f}};
      const float* g = &{p}_GRID[s * {knots}];
      for (int k = 0; k < {knots - 1}; ++k) {{
        basis[k] = (xv >= g[k] && xv < g[k + 1]) ? 1.0f : 0.0f;
      }}
      for (int ord = 1; ord <= {order}; ++ord) {{
        const int n = {knots - 1} - ord;
        for (int k = 0; k < n; ++k) {{
          const float dl = g[k + ord] - g[k];
          const float dr = g[k + ord + 1] - g[k + 1];
          const float l = dl > 1e-10f ? (xv - g[k]) / dl * basis[k] : 0.0f;
          const float r = dr > 1e-10f ? (g[k + ord + 1] - xv) / dr * basis[k + 1] : 0.0f;
          basis[k] = l + r;
        }}
      }}
      const uint32_t base_idx = e * {stride};
      float v = ((float)soh_code_{index}(base_idx) * scale_d) * (xv / (1.0f + expf(-xv)));
      for (int k = 0; k < {basis_n}; ++k) {{
        v += ((float)soh_code_{index}(base_idx + 1 + (uint32_t)k) * scale_d) * basis[k];
      }}
      acc += v;
    }}
    y[d] = acc;
  }}
}}
"""


def _render_float_lut_layer(index: int, row: Mapping[str, Any], sec: str) -> str:
    p = f"SOH_L{index}"
    arrays = "".join((
        _c_array(f"{p}_SRC", row["src"], "uint8_t", section=sec),
        _c_array(f"{p}_OFF", row["offsets"], "uint16_t", section=sec),
        _c_array(f"{p}_LOW", row["lower"], "float", section=sec),
        _c_array(f"{p}_HIGH", row["upper"], "float", section=sec),
        _c_array(f"{p}_TABLE", row["table"], "float", section=sec),
    ))
    out_f, res = row["out_features"], row["resolution"]
    return arrays + f"""
static void soh_layer_{index}(const float* x, float* y, uint32_t* clamp_count, uint32_t*) {{
  for (uint32_t d = 0; d < {out_f}; ++d) {{
    float acc = 0.0f;
    for (uint32_t e = {p}_OFF[d]; e < {p}_OFF[d + 1]; ++e) {{
      const uint32_t s = {p}_SRC[e];
      float v = x[s];
      const float lo = {p}_LOW[s], hi = {p}_HIGH[s];
      if (v < lo) {{ v = lo; ++(*clamp_count); }} else if (v > hi) {{ v = hi; ++(*clamp_count); }}
      const float pos = (v - lo) / (hi - lo) * (float)({res} - 1);
      int32_t left = (int32_t)floorf(pos);
      if (left < 0) left = 0;
      if (left > {res} - 2) left = {res} - 2;
      float frac = pos - (float)left;
      if (frac < 0.0f) frac = 0.0f;
      if (frac > 1.0f) frac = 1.0f;
      const uint32_t base = e * {res} + (uint32_t)left;
      const float v0 = {p}_TABLE[base];
      const float v1 = {p}_TABLE[base + 1];
      acc += v0 + frac * (v1 - v0);
    }}
    y[d] = acc;
  }}
}}
"""


def _render_quant_lut_layer(index: int, row: Mapping[str, Any], sec: str) -> str:
    p = f"SOH_L{index}"
    arrays = "".join((
        _c_array(f"{p}_SRC", row["src"], "uint8_t", section=sec),
        _c_array(f"{p}_OFF", row["offsets"], "uint16_t", section=sec),
        _c_array(f"{p}_LOW", row["lower"], "float", section=sec),
        _c_array(f"{p}_HIGH", row["upper"], "float", section=sec),
        _c_array(f"{p}_SCALE", row["scale"], "float", section=sec),
        _c_array(f"{p}_CODE", row["codes"], str(row["code_ctype"]), section=sec),
    ))
    bits, res, out_f = row["bitwidth"], row["resolution"], row["out_features"]
    if bits == 4:
        getter = f"uint8_t n = {p}_CODE[i >> 1]; int32_t q = (i & 1) ? (n >> 4) : (n & 15); return q >= 8 ? q - 16 : q;"
    else:
        getter = f"return (int32_t){p}_CODE[i];"
    return arrays + f"""
static inline int32_t soh_code_{index}(uint32_t i) {{ {getter} }}
static void soh_layer_{index}(const float* x, float* y, uint32_t* clamp_count, uint32_t* overflow_count) {{
  for (uint32_t d = 0; d < {out_f}; ++d) {{
    int64_t acc = 0;
    for (uint32_t e = {p}_OFF[d]; e < {p}_OFF[d + 1]; ++e) {{
      const uint32_t s = {p}_SRC[e];
      float v = x[s];
      const float lo = {p}_LOW[s], hi = {p}_HIGH[s];
      if (v < lo) {{ v = lo; ++(*clamp_count); }} else if (v > hi) {{ v = hi; ++(*clamp_count); }}
      const float pos = (v - lo) / (hi - lo) * (float)({res} - 1);
      int32_t left = (int32_t)floorf(pos);
      if (left < 0) left = 0;
      if (left > {res} - 2) left = {res} - 2;
      int32_t a = (int32_t)floorf((pos - (float)left) * 32768.0f + 0.5f);
      if (a < 0) a = 0;
      if (a > 32768) a = 32768;
      const uint32_t base = e * {res} + (uint32_t)left;
      const int64_t n = (int64_t)(32768 - a) * soh_code_{index}(base) + (int64_t)a * soh_code_{index}(base + 1);
      const int64_t q = n >= 0 ? (n + 16384) / 32768 : -((-n + 16384) / 32768);
      acc += q;
    }}
    if (acc > 2147483647LL || acc < -2147483648LL) ++(*overflow_count);
    y[d] = (float)acc * {p}_SCALE[d];
  }}
}}
"""


def export_case_header(
    loaded: LoadedSolution,
    *,
    target: str = "host",
    case_id: str | None = None,
    inputs: np.ndarray | None = None,
    input_count: int = 8,
    input_seed: int = 42,
    warmup_iters: int = 2,
    repeats: int = 5,
    inner_iters: int = 4,
) -> CasePayload:
    """生成可直接编译的 case_data.h 头文件与纯模型 payload_bytes 核算结果。"""
    test_inputs = (
        np.ascontiguousarray(inputs, dtype=np.float32)
        if inputs is not None
        else choose_in_domain_inputs(loaded, count=input_count, seed=input_seed)
    )
    expected, traces = compute_reference_traces(loaded, test_inputs)
    layers, breakdown, working_ram, payload_sha = _extract_layers_and_payload(loaded)
    payload_bytes = sum(breakdown.values())
    cid = case_id or f"{loaded.tag}-{payload_sha[:12]}"

    sec = ".rodata.soh_model"
    render_fn = {
        "dense": _render_dense_layer,
        "compact": _render_compact_layer,
        "quantized_compact": _render_quant_compact_layer,
        "float_lut": _render_float_lut_layer,
        "quantized_lut": _render_quant_lut_layer,
    }[loaded.representation]
    layer_code = "".join(render_fn(idx, row, sec) for idx, row in enumerate(layers))

    out_widths = list(loaded.widths[1:])
    max_width = max(loaded.widths)
    calls: list[str] = []
    for idx in range(len(layers)):
        src_buf = "input" if idx == 0 else ("a0" if (idx - 1) % 2 == 0 else "a1")
        dst_buf = "output" if idx == len(layers) - 1 else ("a0" if idx % 2 == 0 else "a1")
        calls.append(f"  soh_layer_{idx}({src_buf}, {dst_buf}, clamp_count, overflow_count);")
        calls.append(
            f"  if (trace) for (int j = 0; j < {out_widths[idx]}; ++j) trace[{idx}][j] = {dst_buf}[j];"
        )

    header = "\n".join([
        "#pragma once",
        "#include <stdint.h>",
        "#include <math.h>",
        f'#define SOH_CASE_ID "{cid}"',
        f'#define SOH_MODEL_TAG "{loaded.tag}"',
        f'#define SOH_TARGET "{target}"',
        f'#define SOH_REPRESENTATION "{loaded.representation}"',
        f'#define SOH_PAYLOAD_DIGEST "{payload_sha}"',
        f"#define SOH_PAYLOAD_BYTES {payload_bytes}UL",
        f"#define SOH_LAYER_COUNT {len(layers)}",
        f"#define SOH_INPUT_DIM {loaded.widths[0]}",
        f"#define SOH_MAX_WIDTH {max_width}",
        f"#define SOH_INPUT_COUNT {int(test_inputs.shape[0])}",
        f"#define SOH_WARMUP {int(warmup_iters)}",
        f"#define SOH_REPEATS {int(repeats)}",
        f"#define SOH_INNER {int(inner_iters)}",
        _c_array("SOH_LAYER_WIDTHS", np.asarray(out_widths, dtype=np.uint8), "uint8_t"),
        _c_array("SOH_INPUTS", test_inputs, "float"),
        _c_array("SOH_EXPECTED", expected, "float"),
        layer_code,
        f"static void soh_model_forward_trace(const float* input, float* output, float trace[{len(layers)}][{max_width}], uint32_t* clamp_count, uint32_t* overflow_count) {{",
        f"  float a0[{max_width}] = {{0.0f}}; float a1[{max_width}] = {{0.0f}};",
        *calls,
        "}",
        "static void soh_model_forward(const float* input, float* output, uint32_t* clamp_count, uint32_t* overflow_count) {",
        "  soh_model_forward_trace(input, output, nullptr, clamp_count, overflow_count);",
        "}",
        "",
    ])

    layer_meta = [
        {"layer": idx, "in_features": row["in_features"], "out_features": row["out_features"]}
        for idx, row in enumerate(layers)
    ]
    return CasePayload(
        case_id=cid,
        tag=loaded.tag,
        representation=loaded.representation,
        payload_bytes=payload_bytes,
        payload_breakdown=breakdown,
        working_ram_bytes=working_ram,
        payload_sha256=payload_sha,
        header_text=header,
        inputs=test_inputs,
        expected_outputs=expected,
        expected_traces=traces,
        layer_meta=layer_meta,
    )
