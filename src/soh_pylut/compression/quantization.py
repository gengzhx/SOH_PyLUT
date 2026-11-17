"""按目标节点共享 scale 的离线量化，以及后续 q-latent 的投影原语。"""

import torch
from torch import nn

from soh_pylut.modeling.layers.quantization import quantized_bounds, round_half_away_from_zero
from soh_pylut.modeling.lut_pikan import LUTKAN


def quantize_lut(source: LUTKAN, bitwidth: int) -> LUTKAN:
    """从 Float 表一次生成 B4/B8/B16；不运行优化、不重新采集域。"""
    q_min, q_max = quantized_bounds(bitwidth)
    result = LUTKAN(
        source.widths, source.active_edges,
        [layer.lower.detach().cpu().tolist() for layer in source.layers],
        [layer.upper.detach().cpu().tolist() for layer in source.layers],
        source.resolution, bitwidth,
    )
    with torch.no_grad():
        for floating, quantized in zip(source.layers, result.layers):
            table = floating.table.detach().cpu()
            destinations = floating.graph.active_dst.cpu().long()
            maximum = torch.zeros(floating.graph.out_features)
            for dst in range(floating.graph.out_features):
                selected = table[destinations == dst]
                if selected.numel():
                    maximum[dst] = selected.abs().max()
            scale = torch.where(
                maximum > 0, maximum / q_max, torch.full_like(maximum, 1.0 / q_max),
            )
            codes = round_half_away_from_zero(table / scale[destinations, None])
            quantized.q_latent.copy_(codes.clamp(q_min, q_max))
            quantized.scale.copy_(scale)
    return result


def project_codes_(network: nn.Module) -> dict[str, int | float | bool]:
    """在 optimizer.step 后投影 latent，保留 Adam moments，不做舍入投影。"""
    count = 0
    maximum = 0.0
    with torch.no_grad():
        for layer in network.layers:
            lower, upper = quantized_bounds(layer.bitwidth)
            excess = torch.maximum(lower - layer.q_latent, layer.q_latent - upper).clamp_min(0)
            count += int(torch.count_nonzero(excess).item())
            maximum = max(maximum, float(excess.max().item()))
            layer.q_latent.clamp_(lower, upper)
    return {
        "projection_count": count, "maximum_pre_projection_excess": maximum,
        "optimizer_moments_reset": False,
    }
