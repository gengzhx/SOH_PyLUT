"""R32 硬量化与严格 STE 原语，离线转换和模型前向共用。"""

import numpy as np
import torch
from torch import Tensor


Q15 = 1 << 15
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def quantized_bounds(bitwidth: int) -> tuple[int, int]:
    """返回 B4/B8/B16 的有符号编码上下界。"""
    if bitwidth not in (4, 8, 16):
        raise ValueError(f"unsupported quantization bitwidth: {bitwidth}")
    return -(1 << (bitwidth - 1)), (1 << (bitwidth - 1)) - 1


def round_half_away_from_zero(value: Tensor) -> Tensor:
    """正负半整数均远离零舍入，不使用 PyTorch 默认取偶规则。"""
    return torch.sign(value) * torch.floor(torch.abs(value) + 0.5)


def ste_replace(soft: Tensor, hard: Tensor) -> Tensor:
    """前向取 hard，反向严格透传 soft 的梯度。"""
    return soft + (hard - soft).detach()


def hard_codes(latent: Tensor, bitwidth: int) -> Tensor:
    """将浮点 code latent 物化为真实 int8/int16 编码；B4 不做 nibble 打包。"""
    lower, upper = quantized_bounds(bitwidth)
    dtype = torch.int16 if bitwidth == 16 else torch.int8
    return round_half_away_from_zero(latent).clamp(lower, upper).to(dtype)


def quantized_interpolation(
    left: Tensor, right: Tensor, fraction: Tensor,
) -> Tensor:
    """R32 float32 硬前向：Q15 权重、编码插值及整数舍入均使用 STE。

    刻意保留参考浮点运算顺序；B16 不宣称与精确整数算术逐码一致。
    """
    alpha_soft = fraction * float(Q15)
    alpha = ste_replace(
        alpha_soft, round_half_away_from_zero(alpha_soft).clamp(0, Q15),
    )
    numerator = (float(Q15) - alpha) * left + alpha * right
    soft = numerator / float(Q15)
    return ste_replace(soft, round_half_away_from_zero(soft))


def integer_interpolation(
    left: np.ndarray, right: np.ndarray, alpha: np.ndarray,
) -> np.ndarray:
    """用 int64 中间量计算独立 oracle，不用浮点近似整数舍入。"""
    numerator = (Q15 - alpha) * left + alpha * right
    return np.sign(numerator) * ((np.abs(numerator) + Q15 // 2) // Q15)
