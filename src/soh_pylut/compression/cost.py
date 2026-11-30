"""压缩表示的张量成本；不把逻辑位宽或 Python 状态称为 MCU 实测资源。"""

from torch import nn

from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.lut_pikan import LUTKAN


def tensor_bytes(module: nn.Module) -> int:
    """统计实际 state_dict 张量字节，包含参数与持久 buffer。"""
    return sum(value.numel() * value.element_size() for value in module.state_dict().values())


def representation_cost(solution: CompactKAN | LUTKAN) -> dict[str, int | str | None]:
    """统计解网络，不计研究 bundle 中的 DDMM、文件头和 optimizer。"""
    active = len(solution.active_edges)
    graph_bytes = sum(tensor_bytes(layer.graph) for layer in solution.layers)
    parameters = sum(parameter.numel() * parameter.element_size() for parameter in solution.parameters())
    result = {
        "evidence": "tensor_accounting_not_target_measurement",
        "active_edge_count": active,
        "graph_bytes": graph_bytes,
        "parameter_bytes": parameters,
        "parameter_count": sum(parameter.numel() for parameter in solution.parameters()),
        "runtime_state_bytes": tensor_bytes(solution),
        "lookup_count_per_sample": 0,
    }
    if isinstance(solution, CompactKAN):
        bits = solution.bitwidth
        if bits is None:
            result.update({
                "representation": "compact",
                "deployment_tensor_bytes": tensor_bytes(solution),
                "edge_evaluations_per_sample": active,
                "basis_terms_per_sample": active * (solution.grid_size + solution.spline_order),
            })
        else:
            storage = 16 if bits == 16 else 8
            entries = active * (1 + solution.grid_size + solution.spline_order)
            scale_bytes = sum(layer.scale.numel() * 4 for layer in solution.layers)
            grid_bytes = sum(layer.grid.numel() * 4 for layer in solution.layers)
            result.update({
                "representation": "quantized_compact",
                "logical_bits": bits,
                "storage_bits": storage,
                "scale_bytes": scale_bytes,
                "deployment_tensor_bytes": entries * storage // 8 + graph_bytes + scale_bytes + grid_bytes,
                "edge_evaluations_per_sample": active,
                "basis_terms_per_sample": active * (solution.grid_size + solution.spline_order),
            })
    else:
        bits = solution.bitwidth
        storage = 32 if bits is None else (16 if bits == 16 else 8)
        entries = active * solution.resolution
        domain_bytes = sum(
            (layer.lower.numel() + layer.upper.numel()) * 4 for layer in solution.layers
        )
        scale_bytes = 0 if bits is None else sum(layer.scale.numel() * 4 for layer in solution.layers)
        result.update({
            "representation": "float_lut" if bits is None else "quantized_lut",
            "resolution": solution.resolution,
            "logical_bits": 32 if bits is None else bits,
            "storage_bits": storage,
            "table_entries": entries,
            "logical_table_bytes": (entries * (32 if bits is None else bits) + 7) // 8,
            "stored_table_bytes": entries * storage // 8,
            "domain_bytes": domain_bytes, "scale_bytes": scale_bytes,
            "deployment_tensor_bytes": entries * storage // 8 + graph_bytes + domain_bytes + scale_bytes,
            "lookup_count_per_sample": active,
        })
    return result
