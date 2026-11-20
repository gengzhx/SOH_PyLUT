"""PINN/PIKAN 的共同输入自动微分与 pair 物理损失。"""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def physics_outputs(
    solution: nn.Module, dynamics: nn.Module, features: Tensor, *, create_graph: bool = True,
) -> dict[str, Tensor]:
    """从 [B,H+1] 计算 u/u_x/u_t/F/f；末列是归一化循环坐标。

    默认保留输入导数到解网络参数的计算图；离线验证可用 create_graph=False。
    支持外层 no_grad，不支持 inference_mode；普通评价无需调用它。
    """
    with torch.enable_grad():
        inputs = features.detach().clone().requires_grad_(True)
        u = solution(inputs)
        gradient = torch.autograd.grad(u.sum(), inputs, create_graph=create_graph)[0]
        u_x, u_t = gradient[:, :-1], gradient[:, -1:]
        dynamic = dynamics(torch.cat((inputs, u, u_x), dim=-1))
        return {"u": u, "u_x": u_x, "u_t": u_t, "F": dynamic, "f": u_t - dynamic}


def physics_pair_loss(
    solution: nn.Module,
    dynamics: nn.Module,
    batch: Mapping[str, Tensor],
    alpha: float,
    beta: float,
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    """计算 data + alpha*PDE + beta*sum(ReLU)，返回总损失、分项及 u1。

    batch 使用 x1/x2[B,F]、y1/y2[B,1]。单调项保留参考的标签差乘积
    和 sum 归约，不改成 mean 或除以循环间隔。
    """
    current = physics_outputs(solution, dynamics, batch["x1"])
    following = physics_outputs(solution, dynamics, batch["x2"])
    data = 0.5 * (
        F.mse_loss(current["u"], batch["y1"])
        + F.mse_loss(following["u"], batch["y2"])
    )
    pde = 0.5 * (current["f"].square().mean() + following["f"].square().mean())
    monotonic = torch.relu(
        (following["u"] - current["u"]) * (batch["y1"] - batch["y2"])
    ).sum()
    total = data + alpha * pde + beta * monotonic
    return total, {"data": data, "pde": pde, "monotonic": monotonic}, current["u"]
