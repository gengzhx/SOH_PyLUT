"""物理损失、输入导数、双网络梯度和参考学习率语义。"""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from soh_pylut.runners.components import build_model
from soh_pylut.tasks.losses import physics_outputs, physics_pair_loss
from soh_pylut.tasks.metrics import SOHRegressionMetric
from soh_pylut.tasks.schedulers import build_warmup_cosine_lr
from soh_pylut.utils.config import compose_config, to_plain_dict


ROOT = Path(__file__).resolve().parents[3]


class AnalyticSolution(nn.Module):
    def forward(self, x):
        return x[:, :1].square() + 3 * x[:, -1:].square()


class AnalyticDynamics(nn.Module):
    def forward(self, z):
        return 0.2 * z[:, :1] + 0.3 * z[:, 17:18] + 0.4 * z[:, 18:19]


def test_physics_derivatives_and_pair_reductions_have_analytic_values():
    x1 = torch.zeros(3, 17, dtype=torch.float64)
    x1[:, 0] = torch.tensor([0.1, 0.2, 0.3])
    x1[:, -1] = torch.tensor([0.2, 0.3, 0.4])
    x2 = x1 + 0.1
    batch = {
        "x1": x1, "x2": x2,
        "y1": torch.full((3, 1), 0.9, dtype=torch.float64),
        "y2": torch.full((3, 1), 0.8, dtype=torch.float64),
    }
    with torch.no_grad():
        result = physics_outputs(AnalyticSolution(), AnalyticDynamics(), x1)
    expected_u = x1[:, :1].square() + 3 * x1[:, -1:].square()
    expected_ux = torch.zeros(3, 16, dtype=torch.float64)
    expected_ux[:, :1] = 2 * x1[:, :1]
    expected_ut = 6 * x1[:, -1:]
    expected_f = 0.2 * x1[:, :1] + 0.3 * expected_u + 0.4 * expected_ux[:, :1]
    for name, expected in (
        ("u", expected_u), ("u_x", expected_ux), ("u_t", expected_ut),
        ("F", expected_f), ("f", expected_ut - expected_f),
    ):
        torch.testing.assert_close(result[name], expected)
    total, components, u1 = physics_pair_loss(
        AnalyticSolution(), AnalyticDynamics(), batch, alpha=0.1, beta=10.0,
    )
    u2 = AnalyticSolution()(x2)
    expected_data = 0.5 * (
        (expected_u - batch["y1"]).square().mean()
        + (u2 - batch["y2"]).square().mean()
    )
    f2 = (
        6 * x2[:, -1:]
        - (0.2 * x2[:, :1] + 0.3 * u2 + 0.4 * (2 * x2[:, :1]))
    )
    expected_pde = 0.5 * ((expected_ut - expected_f).square().mean() + f2.square().mean())
    expected_monotonic = ((u2 - expected_u) * 0.1).relu().sum()
    torch.testing.assert_close(components["data"], expected_data)
    torch.testing.assert_close(components["pde"], expected_pde)
    torch.testing.assert_close(components["monotonic"], expected_monotonic)
    torch.testing.assert_close(total, expected_data + 0.1 * expected_pde + 10 * expected_monotonic)
    torch.testing.assert_close(u1, expected_u)


@pytest.mark.parametrize("name", ["pinn", "pikan"])
def test_pde_loss_reaches_both_solution_and_dynamics(name):
    torch.manual_seed(33)
    cfg = to_plain_dict(
        compose_config(ROOT / "configs", config_name=f"training/soh_{name}")
    )
    model = build_model(cfg["model"]).eval()
    x = torch.linspace(-0.75, 0.75, 51).reshape(3, 17)
    outputs = physics_outputs(model.solution_u, model.dynamical_F, x)
    outputs["f"].square().mean().backward()
    for network in (model.solution_u, model.dynamical_F):
        gradients = [p.grad for p in network.parameters() if p.grad is not None]
        assert gradients
        assert all(torch.isfinite(g).all() for g in gradients)
        assert sum(g.abs().sum() for g in gradients) > 0
    assert not x.requires_grad


@pytest.mark.parametrize("metric", ["mae", "mape", "mse", "rmse", "count"])
def test_metrics_match_full_numpy_statistics_not_mean_of_batches(metric):
    prediction = torch.tensor([0.9, 0.8, 1.0], dtype=torch.float64)
    target = torch.tensor([1.0, 0.8, 0.5], dtype=torch.float64)
    statistic = SOHRegressionMetric(metric)
    statistic.update(prediction[:2], target[:2])
    statistic.update(prediction[2:], target[2:])
    error = (prediction - target).numpy()
    expected = {
        "mae": np.abs(error).mean(),
        "mape": (np.abs(error) / target.numpy()).mean(),
        "mse": np.square(error).mean(),
        "rmse": np.sqrt(np.square(error).mean()),
        "count": 3,
    }
    assert statistic.compute().item() == pytest.approx(expected[metric])
    statistic.reset()
    statistic.update(target, target)
    assert statistic.compute().item() == (3 if metric == "count" else 0)


def test_mape_preserves_fraction_and_reference_epsilon():
    statistic = SOHRegressionMetric("mape")
    statistic.update(torch.tensor([0.9, 0.8]), torch.tensor([1.0, 0.8]))
    assert statistic.compute().item() == pytest.approx(0.05)
    statistic.reset()
    statistic.update(torch.tensor([1.0]), torch.tensor([0.0]))
    assert statistic.compute().item() == 1 / np.finfo(np.float64).eps


def test_warmup_cosine_trace_and_state_restore():
    parameter = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.Adam([parameter], lr=0.01)
    schedule = build_warmup_cosine_lr(optimizer, total_epochs=200)
    rates = []
    for epoch in range(200):
        rates.append(optimizer.param_groups[0]["lr"])
        expected = (
            0.002 + (0.01 - 0.002) * epoch / 30 if epoch < 30
            else 0.0002 + 0.5 * (0.01 - 0.0002) * (
                1 + np.cos(np.pi * (epoch - 30) / 170)
            )
        )
        assert rates[-1] == pytest.approx(expected)
        optimizer.step()
        schedule.step()
        if epoch == 40:
            optimizer_state = optimizer.state_dict()
            scheduler_state = schedule.state_dict()
            resumed_optimizer = torch.optim.Adam([nn.Parameter(torch.ones(1))], lr=0.01)
            resumed = build_warmup_cosine_lr(resumed_optimizer, total_epochs=200)
            resumed_optimizer.load_state_dict(optimizer_state)
            resumed.load_state_dict(scheduler_state)
    assert rates[0] == pytest.approx(0.002)
    assert rates[30] == pytest.approx(0.01)
    assert 0.0002 < rates[-1] < 0.001
    resumed_optimizer.step()
    resumed.step()
    assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(rates[42])


@pytest.mark.parametrize("epochs", [1, 2, 30])
def test_short_smoke_scheduler_uses_finite_rates(epochs):
    optimizer = torch.optim.Adam([nn.Parameter(torch.ones(1))], lr=0.01)
    scheduler = build_warmup_cosine_lr(optimizer, total_epochs=epochs)
    for _ in range(epochs):
        assert np.isfinite(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
