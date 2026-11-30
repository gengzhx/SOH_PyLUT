"""压缩算法、硬前向、梯度与资产契约；测试不依赖本地 reference_code。"""

from copy import deepcopy
import hashlib
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from soh_pylut.compression.artifacts import (
    load_model_asset, save_model_asset,
)
from soh_pylut.compression.cost import representation_cost
from soh_pylut.compression.domains import LayerDomain, trace_domains
from soh_pylut.compression.lut_builder import build_float_lut, sample_active_edges
from soh_pylut.compression.pruning import (
    build_nested_masks, build_pruned_mask, edge_importance, endpoint_trajectories, rank_edges,
)
from soh_pylut.compression.quantization import (
    project_codes_,
    quantize_compact_kan,
    quantize_lut,
)
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.layers.active_edges import all_active_edges, validate_active_edges
from soh_pylut.modeling.layers.bspline_kan import BSplineKAN
from soh_pylut.modeling.layers.quantization import quantized_bounds, round_half_away_from_zero
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.runners.components import build_model, build_task
from soh_pylut.tasks.losses import physics_outputs, physics_pair_loss
from soh_pylut.tasks.schedulers import build_pruning_lr
from soh_pylut.utils.config import compose_config, to_plain_dict


ROOT = Path(__file__).resolve().parents[3]
WIDTHS = (17, 60, 60, 32, 32, 1)


def _state_hash(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _cfg():
    return to_plain_dict(compose_config(ROOT / "configs", config_name="training/soh_pikan"))


def _quotas():
    return {
        12.5: [128, 450, 240, 128, 4],
        25.0: [255, 900, 480, 256, 8],
        50.0: [510, 1800, 960, 512, 16],
        75.0: [765, 2700, 1440, 768, 24],
        100.0: [1020, 3600, 1920, 1024, 32],
    }


def test_build_pruned_mask_produces_valid_reachable_graph():
    rankings = _rankings()
    for retention in (12.5, 25.0, 50.0, 100.0):
        edges = build_pruned_mask(WIDTHS, rankings, retention)
        assert validate_active_edges(WIDTHS, edges) == edges
    assert build_pruned_mask(WIDTHS, rankings, 100.0) == all_active_edges(WIDTHS)


def _rankings():
    scores = [
        np.fromfunction(
            lambda dst, src: (dst * 97 + src * 31 + layer * 7) % 101,
            (target, source),
        )
        for layer, (source, target) in enumerate(zip(WIDTHS, WIDTHS[1:]))
    ]
    return rank_edges(scores)


def _masked_forward(dense, edges, value):
    for index, layer in enumerate(dense.layers):
        full = layer.edge_values(value)
        mask = full.new_zeros((layer.in_features, layer.out_features))
        for layer_id, dst, src in edges:
            if layer_id == index:
                mask[src, dst] = 1
        value = (full * mask).sum(dim=1)
    return value


def _float_lut():
    model = LUTKAN(
        [3, 2], [(0, 0, 0), (0, 0, 2), (0, 1, 1)],
        [[-1.0] * 3], [[1.0] * 3], 5,
    )
    model.layers[0].table.copy_(torch.tensor([
        [-1.0, -0.5, 0.0, 0.5, 1.0],
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        [1.0, 0.5, 0.0, -0.5, -1.0],
    ]))
    return model


def test_importance_is_battery_macro_full_phi_with_byte_deduplication():
    model = BSplineKAN([1, 1])
    with torch.no_grad():
        model.layers[0].base_weight.fill_(1)
        model.layers[0].spline_weight.zero_()
    train = {
        "x1": torch.tensor([[0.0], [1.0], [1.0], [2.0]]),
        "x2": torch.tensor([[1.0], [1.0], [1.0], [3.0]]),
        "battery_index": torch.tensor([0, 0, 0, 1]),
    }
    trajectories = endpoint_trajectories(train)
    assert [part.flatten().tolist() for part in trajectories] == [[0.0, 1.0], [2.0, 3.0]]
    result = edge_importance(model, train, chunk_size=1)[0]
    expected = (
        torch.nn.functional.silu(torch.tensor([0.0, 1.0])).abs().mean()
        + torch.nn.functional.silu(torch.tensor([2.0, 3.0])).abs().mean()
    ) / 2
    assert result.dtype == np.float64
    assert result[0, 0] == pytest.approx(float(expected), rel=1e-7)
    assert result[0, 0] != pytest.approx(float(torch.nn.functional.silu(train["x1"]).mean()))
    assert model.training  # 统计不改变调用方的 train/eval 状态。


def test_masks_are_exact_nested_reachable_and_use_deterministic_ties():
    rankings = _rankings()
    assert rankings[0] == tuple(sorted(rankings[0], key=lambda row: (-row[0], row[1], row[2])))
    masks = build_nested_masks(WIDTHS, rankings, _quotas())
    previous = set()
    for retention, counts in _quotas().items():
        edges = masks[retention]
        assert previous.issubset(edges)
        assert validate_active_edges(WIDTHS, edges) == edges
        assert [sum(edge[0] == layer for edge in edges) for layer in range(5)] == counts
        previous = set(edges)
    assert masks[100.0] == all_active_edges(WIDTHS)
    output_sources = {src for layer, _, src in masks[25.0] if layer == 4}
    assert {
        (dst, src) for layer, dst, src in masks[25.0] if layer == 3
    } == {(dst, src) for dst in output_sources for src in range(32)}


def test_active_graph_rejects_reordering_duplicates_dead_and_unreachable_edges():
    edges = ((0, 0, 0), (1, 0, 0))
    assert validate_active_edges([2, 2, 1], edges) == edges
    for invalid in (
        edges[::-1], edges + (edges[-1],),
        ((0, 0, 0), (1, 0, 1)),
        ((0, 0, 0), (0, 1, 1), (1, 0, 0)),
        ((0, 2, 0), (1, 0, 0)),
    ):
        with pytest.raises(ValueError):
            validate_active_edges([2, 2, 1], invalid)


@pytest.mark.parametrize("retention", [12.5, 25.0, 50.0, 75.0, 100.0])
def test_compact_has_only_active_parameters_and_matches_masked_dense(retention):
    torch.manual_seed(947)
    dense = build_model(_cfg()["model"]).solution_u
    edges = build_nested_masks(WIDTHS, _rankings(), _quotas())[retention]
    original = _state_hash(dense)
    compact = CompactKAN.from_dense(dense, edges)
    assert _state_hash(dense) == original
    assert sum(parameter.numel() for parameter in compact.parameters()) == 10 * len(edges)
    assert all(layer.base_weight.ndim == 1 for layer in compact.layers)
    assert all(layer.graph.active_src.dtype == torch.int16 for layer in compact.layers)
    assert all(layer.graph.offsets.dtype == torch.int32 for layer in compact.layers)
    x = torch.linspace(-0.8, 0.8, 51).reshape(3, 17).requires_grad_()
    expected = _masked_forward(dense, edges, x)
    actual = compact(x)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    actual_gradient = torch.autograd.grad(actual.sum(), x, create_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected.sum(), x, create_graph=True)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-6, rtol=1e-5)
    actual_second = torch.autograd.grad(actual_gradient.sum(), x)[0]
    expected_second = torch.autograd.grad(expected_gradient.sum(), x)[0]
    torch.testing.assert_close(actual_second, expected_second, atol=1e-6, rtol=1e-5)
    if retention == 100:
        torch.testing.assert_close(actual, dense(x), atol=1e-6, rtol=1e-5)


def test_frozen_ddmm_keeps_parameter_hash_and_physics_gradient_to_compact_solution():
    cfg = _cfg()
    model = build_model(cfg["model"])
    edges = build_nested_masks(WIDTHS, _rankings(), _quotas())[25.0]
    model.solution_u = CompactKAN.from_dense(model.solution_u, edges)
    cfg["task"]["optimizer"]["dynamics"] = None
    task = build_task(cfg["task"], model=model)
    assert all(not parameter.requires_grad for parameter in model.dynamical_F.parameters())
    configured = task.configure_optimizers()
    assert len(configured[0]) == 1
    parameters = configured[0][0].param_groups[0]["params"]
    assert {id(parameter) for parameter in parameters} == {id(parameter) for parameter in model.solution_u.parameters()}
    before = _state_hash(model.dynamical_F)
    batch = {
        "x1": torch.rand(4, 17) * 1.5 - 0.75,
        "x2": torch.rand(4, 17) * 1.5 - 0.75,
        "y1": torch.full((4, 1), 0.9), "y2": torch.full((4, 1), 0.89),
    }
    outputs = physics_outputs(model.solution_u, model.dynamical_F, batch["x1"])
    assert set(outputs) == {"u", "u_x", "u_t", "F", "f"}
    loss, _, _ = physics_pair_loss(model.solution_u, model.dynamical_F, batch, 0.001, 1.0)
    loss.backward()
    configured[0][0].step()
    assert _state_hash(model.dynamical_F) == before
    assert all(parameter.grad is None for parameter in model.dynamical_F.parameters())
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) for parameter in model.solution_u.parameters())


def test_pruning_scheduler_matches_reference_epoch_sequence_and_resume():
    parameter = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.Adam([parameter], lr=0.001)
    scheduler = build_pruning_lr(optimizer, total_epochs=200)
    rates = []
    for _ in range(200):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[:2] == pytest.approx([0.0002, 0.0002])
    assert rates[29] == pytest.approx(0.0002 + 0.0008 * 28 / 29)
    assert rates[30:32] == pytest.approx([0.001, 0.001])
    expected_last = 0.00002 + 0.5 * 0.00098 * (1 + np.cos(np.pi * 168 / 170))
    assert rates[-1] == pytest.approx(expected_last)
    resumed_optimizer = torch.optim.Adam([parameter], lr=0.001)
    resumed = build_pruning_lr(resumed_optimizer, total_epochs=200)
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    resumed.load_state_dict(scheduler.state_dict())
    assert resumed.last_epoch == 200
    assert resumed_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]


def test_domains_trace_current_only_with_margin_floor_and_restore_mode():
    dense = BSplineKAN([1, 1])
    compact = CompactKAN.from_dense(dense, all_active_edges([1, 1]))
    domains = trace_domains(compact, torch.tensor([[0.0], [0.8]]), batch_size=1)
    torch.testing.assert_close(domains[0].lower, torch.tensor([-0.016]))
    torch.testing.assert_close(domains[0].upper, torch.tensor([0.816]))
    assert compact.training
    constant = trace_domains(compact, torch.tensor([[0.25], [0.25]]))[0]
    torch.testing.assert_close(constant.lower, torch.tensor([0.2499]))
    torch.testing.assert_close(constant.upper, torch.tensor([0.2501]))
    with pytest.raises(ValueError, match="nonempty finite"):
        trace_domains(compact, torch.empty(0, 1))


@pytest.mark.parametrize("resolution", [2, 4, 16, 128])
def test_lut_samples_full_edges_and_reproduces_closed_grid_nodes(resolution):
    torch.manual_seed(42)
    dense = BSplineKAN([2, 2])
    edges = all_active_edges([2, 2])
    compact = CompactKAN.from_dense(dense, edges)
    lower, upper = torch.tensor([-1.2, -0.7]), torch.tensor([1.3, 0.9])
    domain = LayerDomain(lower, upper, lower, upper)
    floating = build_float_lut(compact, [domain], resolution)
    fraction = torch.linspace(0, 1, resolution)
    nodes = lower[:, None] + (upper - lower)[:, None] * fraction
    layer = compact.layers[0]
    table = sample_active_edges(layer, nodes[layer.graph.active_src.long()])
    full = dense.layers[0].edge_values(nodes.T)
    expected = full[:, layer.graph.active_src.long(), layer.graph.active_dst.long()].T
    torch.testing.assert_close(table, expected, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(floating(nodes.T), compact(nodes.T), atol=1e-6, rtol=1e-5)


def test_float_lut_clamp_counts_and_reference_coordinate_gradient():
    model = _float_lut()
    value = torch.tensor([[-2.0, 0.25, 2.0]], requires_grad=True)
    output, rows = model(value, return_telemetry=True)
    torch.testing.assert_close(output, torch.tensor([[1.0, -0.25]]))
    assert rows[0]["clamp_count"] == 2
    assert rows[0]["lookup_count"] == 3
    assert rows[0]["maximum_clamp_distance"] == 1
    output.sum().backward()
    # R32 在输入 STE clamp 后还有普通坐标 clamp。PyTorch 2.15 的精确边界梯度
    # 为 0，较早版本可能为 1；保持源表达式，而非把旧版本观测当作跨版本常数。
    endpoints = torch.tensor([0.0, 4.0], requires_grad=True)
    boundary_gradient = torch.autograd.grad(endpoints.clamp(0, 4).sum(), endpoints)[0]
    torch.testing.assert_close(value.grad, torch.tensor([[
        boundary_gradient[0], -1.0, 2 * boundary_gradient[1],
    ]]))
    interior = torch.tensor([[-0.5, 0.25, 0.5]], requires_grad=True)
    model(interior).sum().backward()
    torch.testing.assert_close(interior.grad, torch.tensor([[1.0, -1.0, 2.0]]))


@pytest.mark.parametrize("bits,bounds,dtype", [
    (4, (-8, 7), torch.int8), (8, (-128, 127), torch.int8),
    (16, (-32768, 32767), torch.int16),
])
def test_quantization_codes_per_destination_scale_and_oracle(bits, bounds, dtype):
    floating = _float_lut()
    model = quantize_lut(floating, bits)
    assert quantized_bounds(bits) == bounds
    assert model.layers[0].hard_codes().dtype == dtype
    torch.testing.assert_close(model.layers[0].scale, torch.tensor([2 / bounds[1], 1 / bounds[1]]))
    value = torch.tensor([[-0.75, 0.25, 0.6], [1.5, -2.0, -1.5]])
    actual, rows = model(value, return_telemetry=True)
    np.testing.assert_allclose(actual.detach().numpy(), model.integer_oracle(value.numpy()), atol=1e-6, rtol=0)
    assert rows[0]["accumulator_overflow_count"] == 0
    cost = representation_cost(model)
    assert cost["storage_bits"] == (16 if bits == 16 else 8)
    assert cost["stored_table_bytes"] == 15 * (2 if bits == 16 else 1)
    assert cost["deployment_tensor_bytes"] > cost["stored_table_bytes"]
    assert cost["runtime_state_bytes"] > cost["deployment_tensor_bytes"]
    empty = deepcopy(floating)
    empty.layers[0].table.zero_()
    zero = quantize_lut(empty, bits)
    torch.testing.assert_close(zero.layers[0].scale, torch.full((2,), 1 / bounds[1]))
    assert torch.count_nonzero(zero.layers[0].hard_codes()) == 0


def test_rounding_is_half_away_and_b16_float_simulation_difference_is_explicit():
    torch.testing.assert_close(
        round_half_away_from_zero(torch.tensor([-1.5, -0.5, 0.5, 1.5])),
        torch.tensor([-2.0, -1.0, 1.0, 2.0]),
    )
    source = LUTKAN([1, 1], [(0, 0, 0)], [[0.0]], [[1.0]], 2)
    source.layers[0].table.copy_(torch.tensor([[32767.0, 32766.0]]))
    model = quantize_lut(source, 16)
    value = torch.tensor([[16385 / 32768]])
    assert model(value).item() == 32767
    assert model.integer_oracle(value.numpy()).item() == 32766


def test_code_ste_and_projection_do_not_reset_adam_moments():
    model = quantize_lut(_float_lut(), 4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0)
    x = torch.tensor([[0.1, 0.2, 0.3]], requires_grad=True)
    model(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(layer.q_latent.grad is not None for layer in model.layers)
    optimizer.step()
    moments = optimizer.state[model.layers[0].q_latent]["exp_avg"].clone()
    with torch.no_grad():
        model.layers[0].q_latent[0, :2] = torch.tensor([99.0, -99.0])
    projected = project_codes_(model)
    assert projected["projection_count"] >= 2
    assert projected["optimizer_moments_reset"] is False
    torch.testing.assert_close(optimizer.state[model.layers[0].q_latent]["exp_avg"], moments)
    assert model.layers[0].q_latent.detach().max() <= 7
    assert model.layers[0].q_latent.detach().min() >= -8


def test_lut_rejects_unsupported_bits_invalid_domains_and_nonfinite_inputs():
    with pytest.raises(ValueError, match="unsupported"):
        quantize_lut(_float_lut(), 12)
    with pytest.raises(ValueError, match="strictly increasing"):
        LUTKAN([1, 1], [(0, 0, 0)], [[1.0]], [[1.0]], 2)
    with pytest.raises(ValueError, match="nonfinite"):
        _float_lut()(torch.tensor([[float("nan"), 0.0, 0.0]]))


@pytest.mark.parametrize("bits", [None, 4, 8, 16])
def test_asset_is_self_contained_stores_real_codes_and_rejects_overwrite(tmp_path, bits):
    cfg = _cfg()
    model = build_model(cfg["model"])
    model.solution_u = CompactKAN.from_dense(model.solution_u, all_active_edges(WIDTHS))
    domains = trace_domains(model.solution_u, torch.rand(4, 17))
    solution = build_float_lut(model.solution_u, domains, 4)
    if bits is not None:
        solution = quantize_lut(solution, bits)
    model.solution_u = solution
    asset_file = tmp_path / "asset.pt"
    saved = save_model_asset(asset_file, model, cfg["model"])
    with pytest.raises(FileExistsError):
        save_model_asset(asset_file, model, cfg["model"])
    moved = tmp_path / "independent" / "asset.pt"
    moved.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(saved, moved)
    restored = load_model_asset(moved)
    x = torch.rand(3, 17)
    torch.testing.assert_close(restored({"x1": x})["y"], model({"x1": x})["y"], atol=0, rtol=0)
    assert _state_hash(restored.dynamical_F) == _state_hash(model.dynamical_F)
    assert all(not parameter.requires_grad for parameter in restored.dynamical_F.parameters())
    if bits is not None:
        payload = torch.load(saved, map_location="cpu", weights_only=False)
        state = payload["state_dict"]
        expected_dtype = torch.int16 if bits == 16 else torch.int8
        assert all(
            value.dtype == expected_dtype
            for key, value in state.items() if key.endswith("q_latent")
        )


@pytest.mark.parametrize("bits", [4, 8, 16])
def test_quantize_compact_kan_forward_ste_cost_and_asset_roundtrip(tmp_path, bits):
    cfg = _cfg()
    torch.manual_seed(123)
    model = build_model(cfg["model"])
    float_compact = CompactKAN.from_dense(model.solution_u, all_active_edges(WIDTHS))
    quantized = quantize_compact_kan(float_compact, bits)

    assert quantized.bitwidth == bits
    assert len(quantized.active_edges) == len(float_compact.active_edges)
    expected_dtype = torch.int16 if bits == 16 else torch.int8
    q_min, q_max = quantized_bounds(bits)
    for layer in quantized.layers:
        codes = layer.hard_codes()
        assert codes.dtype == expected_dtype
        assert int(codes.min()) >= q_min and int(codes.max()) <= q_max

    x = torch.rand(4, 17)
    y_float = float_compact(x)
    y_quant = quantized(x)
    assert torch.isfinite(y_quant).all()
    if bits == 16:
        torch.testing.assert_close(y_quant, y_float, atol=1e-3, rtol=1e-3)

    # STE 与二阶输入导数（物理后校准必需）均可正常反传
    quantized.zero_grad()
    phys = physics_outputs(quantized, model.dynamical_F, x, create_graph=True)
    phys["f"].square().mean().backward()
    assert any(
        layer.q_latent.grad is not None and layer.q_latent.grad.abs().sum().item() > 0.0
        for layer in quantized.layers
    )

    # project_codes_ 复用生效
    with torch.no_grad():
        quantized.layers[0].q_latent[0, 0] = float(q_max + 5)
    proj = project_codes_(quantized)
    assert proj["projection_count"] >= 1
    assert float(quantized.layers[0].q_latent.max()) <= q_max

    # 成本统计与真实 int8/int16 资产落盘重建
    float_cost = representation_cost(float_compact)
    quant_cost = representation_cost(quantized)
    assert quant_cost["representation"] == "quantized_compact"
    assert quant_cost["logical_bits"] == bits
    assert quant_cost["deployment_tensor_bytes"] < float_cost["deployment_tensor_bytes"]

    model.solution_u = quantized
    saved = save_model_asset(tmp_path / f"quant_b{bits}.pt", model, cfg["model"])
    payload = torch.load(saved, map_location="cpu", weights_only=False)
    assert all(
        value.dtype == expected_dtype
        for key, value in payload["state_dict"].items() if key.endswith("q_latent")
    )
    restored = load_model_asset(saved)
    assert isinstance(restored.solution_u, CompactKAN)
    assert restored.solution_u.bitwidth == bits
    torch.testing.assert_close(restored({"x1": x})["y"], model({"x1": x})["y"], atol=0, rtol=0)
