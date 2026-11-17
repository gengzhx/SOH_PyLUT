"""六模型结构、数据接口及 KAN 的局部数学验证。"""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader

from soh_pylut.data.datasets import SOHPairDataset
from soh_pylut.modeling.layers.bspline_kan import BSplineKANLayer
from soh_pylut.modeling.mlp import Sin
from soh_pylut.runners.components import build_model, build_task
from soh_pylut.utils.config import compose_config, to_plain_dict


ROOT = Path(__file__).resolve().parents[3]
PARAMETERS = {
    "mlp": 7781, "cnn": 8465, "kan": 75960,
    "transformer": 12801, "pinn": 13602, "pikan": 132960,
}


@pytest.fixture(autouse=True)
def single_thread():
    """小张量测试避免大量 CPU 线程调度开销，结束后恢复进程设置。"""
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def config(name: str) -> dict:
    return to_plain_dict(
        compose_config(ROOT / "configs", config_name=f"training/soh_{name}")
    )


@pytest.mark.parametrize("name,count", PARAMETERS.items())
def test_six_model_config_forward_gradients_and_roundtrip(name, count):
    torch.manual_seed(2026)
    cfg = config(name)
    model = build_model(cfg["model"]).eval()
    assert sum(parameter.numel() for parameter in model.parameters()) == count
    x = torch.linspace(-0.8, 0.8, 51).reshape(3, 17)
    prediction = model({"x1": x})["y"]
    assert prediction.shape == (3, 1)
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    assert any(
        parameter.grad is not None and parameter.grad.abs().sum() > 0
        for parameter in model.parameters()
    )
    # 物理模型 DDMM 不参与普通推理，必须由物理损失单独覆盖其梯度。
    if name in ("pinn", "pikan"):
        assert all(p.grad is None for p in model.dynamical_F.parameters())
    stream = BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = build_model(cfg["model"]).eval()
    restored.load_state_dict(torch.load(stream, weights_only=True))
    torch.testing.assert_close(restored({"x1": x})["y"], prediction)
    assert restored({"x1": x[:1]})["y"].shape == (1, 1)
    task = build_task(cfg["task"], model=model)
    assert task.automatic_optimization == (name not in ("pinn", "pikan"))
    assert cfg["execution"]["post_fit_test"] is False
    assert cfg["trainer"]["max_epochs"] == 200
    assert cfg["trainer"]["limit_train_batches"] == 1.0
    assert isinstance(cfg["trainer"]["limit_train_batches"], float)
    assert cfg["data"]["dataloader"]["train"]["batch_size"] == 512
    assert cfg["runtime"]["accelerator"] == "gpu"
    assert cfg["data"]["dataset_root"] == "data/processed/hust_battery_v001"


def test_pair_dataset_preserves_arrays_transform_and_default_collation():
    x = np.arange(85, dtype=np.float32).reshape(5, 17)
    y = np.linspace(0.9, 0.8, 5, dtype=np.float32).reshape(5, 1)
    arrays = {
        "x1": x, "x2": x + 1, "y1": y, "y2": y - 0.01,
        "cycle_index1": np.arange(5, dtype=np.int64) * 2,
        "cycle_index2": np.arange(5, dtype=np.int64) * 2 + 2,
    }
    dataset = SOHPairDataset(arrays)
    assert len(dataset) == 5
    batch = next(iter(DataLoader(dataset, batch_size=3)))
    assert set(batch) == {*arrays, "sample_id"}
    for key in ("x1", "x2"):
        assert batch[key].shape == (3, 17)
        assert batch[key].dtype == torch.float32
    for key in ("y1", "y2"):
        assert batch[key].shape == (3, 1)
        assert batch[key].dtype == torch.float32
    for key in ("cycle_index1", "cycle_index2", "sample_id"):
        assert batch[key].dtype == torch.int64
        assert batch[key].shape == (3,)
    torch.testing.assert_close(batch["x1"], torch.from_numpy(x[:3]))
    torch.testing.assert_close(batch["sample_id"], torch.arange(3))
    transformed = SOHPairDataset(arrays, transform=lambda sample: {**sample, "seen": True})
    assert transformed[1]["seen"] is True
    np.testing.assert_array_equal(arrays["x1"], x)

    with_battery = SOHPairDataset({
        **arrays,
        "battery_index": np.array([0, 0, 1, 1, 1], dtype=np.int64),
    })
    assert with_battery[2]["battery_index"].dtype == torch.int64
    assert with_battery[2]["battery_index"].item() == 1


@pytest.mark.parametrize(
    "name,expected",
    [
        ("mlp", [0.0564634502, -0.0221339054, -0.1132345796]),
        ("cnn", [-0.2806507051, -0.2811793685, -0.2851621211]),
        ("kan", [-0.0002905229, -0.0005254366, -0.0014249883]),
        ("transformer", [0.2295442522, -0.0262480825, -0.3185229301]),
        ("pinn", [0.6255410314, 0.1732393652, -0.3197711110]),
        ("pikan", [-0.0002905229, -0.0005254366, -0.0014249883]),
    ],
)
def test_seeded_forward_matches_frozen_reference_observations(name, expected):
    """固定输入的参考观测值；测试不导入 reference_code 或依赖其存在。"""
    torch.manual_seed(947)
    model = build_model(config(name)["model"]).eval()
    x = torch.linspace(-0.8, 0.8, 51).reshape(3, 17)
    torch.testing.assert_close(
        model({"x1": x})["y"].flatten(),
        torch.tensor(expected), rtol=1e-5, atol=1e-7,
    )


def test_mlp_and_pinn_keep_distinct_initialization_and_dropout():
    ordinary = build_model(config("mlp")["model"]).network
    solution = build_model(config("pinn")["model"]).solution_u
    assert [type(layer) for layer in ordinary.encoder.network] == [
        torch.nn.Linear, Sin, torch.nn.Linear, Sin,
        torch.nn.Dropout, torch.nn.Linear,
    ]
    assert any(
        torch.count_nonzero(layer.bias)
        for layer in ordinary.modules() if isinstance(layer, torch.nn.Linear)
    )
    assert all(
        torch.count_nonzero(layer.bias) == 0
        for layer in solution.modules() if isinstance(layer, torch.nn.Linear)
    )
    transformer = build_model(config("transformer")["model"]).network
    assert len(transformer.encoder.layers) == 1
    assert transformer.encoder.layers[0].self_attn.num_heads == 4


@pytest.mark.parametrize("standalone", [True, False])
def test_kan_full_edges_reduce_to_forward_and_have_input_derivatives(standalone):
    torch.manual_seed(42)
    layer = BSplineKANLayer(
        3, 2, enable_standalone_scale_spline=standalone,
        scale_spline=0.7,
    ).double()
    x = torch.tensor([[-0.71, -0.13, 0.57]], dtype=torch.float64, requires_grad=True)
    assert layer.b_splines(x).shape == (1, 3, 8)
    torch.testing.assert_close(layer.b_splines(x).sum(-1), torch.ones_like(x))
    edges = layer.edge_values(x)
    assert edges.shape == (1, 3, 2)
    torch.testing.assert_close(edges.sum(1), layer(x))
    assert torch.autograd.gradcheck(layer, (x,), eps=1e-6, atol=1e-5)
    assert torch.autograd.gradgradcheck(layer, (x,), eps=1e-6, atol=1e-5)
    assert torch.isfinite(layer(torch.tensor([[1.0, -1.0, 2.0]]).double())).all()


@pytest.mark.parametrize("name", ["mlp", "pinn"])
def test_early_stopping_matches_strict_counter_threshold(name):
    cfg = config(name)
    callback = instantiate(cfg["callbacks"]["early_stopping"])
    threshold = 10 if name == "mlp" else 20
    assert callback._evaluate_stopping_criteria(torch.tensor(1.0))[0] is False
    for _ in range(threshold):
        assert callback._evaluate_stopping_criteria(torch.tensor(1.0))[0] is False
    assert callback._evaluate_stopping_criteria(torch.tensor(1.0))[0] is True
