"""连续剪枝模型与量化 LUT 的后校准；训练循环由公共 Lightning runner 拥有。"""

from collections.abc import Callable, Mapping
from typing import Any

import torch
from lightning.pytorch import LightningModule
from torch import nn
from torch.optim import Optimizer

from soh_pylut.compression.quantization import project_codes_
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.tasks.losses import physics_outputs


def calibration_data_loss(solution, batch):
    """双端点监督 MSE、单调损失与分端点误差统计。"""
    count = len(batch["y1"])
    predictions = solution(torch.cat((batch["x1"], batch["x2"]), dim=0))
    pred1, pred2 = predictions[:count], predictions[count:]
    err1 = (pred1 - batch["y1"]).square()
    err2 = (pred2 - batch["y2"]).square()
    loss = 0.5 * (err1.mean() + err2.mean())
    monotonic = torch.relu((pred2 - pred1) * (batch["y1"] - batch["y2"])).sum()
    statistics = [
        (err1.sum(), count),
        (err2.sum(), len(batch["y2"])),
    ]
    return loss, monotonic, statistics


def calibration_physics_loss(
    solution,
    dynamics,
    batch,
    *,
    create_graph: bool = True,
    physics_scale: float = 1.0,
):
    """冻结 DDMM 的双端点 PDE 残差；支持速率缩放与同电池打乱目标速率负对照。"""
    count = len(batch["x1"])
    features = torch.cat((batch["x1"], batch["x2"]))
    if "x1_target" in batch:
        with torch.enable_grad():
            inputs = features.detach().clone().requires_grad_(True)
            u = solution(inputs)
            u_t = torch.autograd.grad(u.sum(), inputs, create_graph=create_graph)[0][:, -1:]
        target_features = torch.cat((batch["x1_target"], batch["x2_target"]))
        target_rate = physics_outputs(
            solution, dynamics, target_features, create_graph=False,
        )["F"].detach()
        residual = u_t - physics_scale * target_rate
    else:
        outputs = physics_outputs(solution, dynamics, features, create_graph=create_graph)
        residual = outputs["u_t"] - physics_scale * outputs["F"]
    return 0.5 * (
        residual[:count].square().mean() + residual[count:].square().mean()
    )


def calibration_raw_physics_loss(solution, batch):
    """基于可见标签子集同电芯相邻观测点的经验差分斜率残差（无 DDMM）。"""
    count = len(batch["x1"])
    predictions = solution(torch.cat((batch["x1"], batch["x2"]), dim=0))
    pred1, pred2 = predictions[:count], predictions[count:]
    pred_slope = (pred2 - pred1) / batch["dt"]
    return (pred_slope - batch["target_slope"]).square().mean()


def calibration_anchor_loss(solution, anchors, *, target_soh: float = 1.0):
    """每块电池一个固定早期输入，对 SOH 先验计算等权 MSE，不消费测量标签。"""
    return (solution(anchors["x1"]) - target_soh).square().mean()


class SOHPostCalibrationTask(LightningModule):
    """单优化器后校准；冻结动力学网络并微调解网络（量化模型在步后投影 q_latent）。"""

    def __init__(
        self,
        model: nn.Module,
        method: str,
        optimizer: Callable[..., Optimizer],
        alpha: float = 0.001,
        beta: float = 0.0,
        lr_schedule: Mapping[str, Any] | None = None,
        anchor_soh: float = 1.0,
        anchor_weight: float = 1.0,
        physics_scale: float = 1.0,
    ):
        super().__init__()
        if method not in ("data_only", "data_physics", "data_raw_physics", "physics_only"):
            raise ValueError(f"unsupported training method: {method}")
        if not any(param.requires_grad for param in model.solution_u.parameters()):
            raise ValueError("model.solution_u has no trainable parameters (Float LUT cannot be postcalibrated)")
        self.model = model
        self.method = method
        self.alpha, self.beta = alpha, beta
        self.anchor_soh, self.anchor_weight = anchor_soh, anchor_weight
        self.physics_scale = float(physics_scale)
        self._optimizer_factory, self._lr_schedule = optimizer, lr_schedule
        self.model.dynamical_F.requires_grad_(False)

    def forward(self, batch):
        return self.model(batch)

    def on_train_epoch_start(self):
        self.model.dynamical_F.eval()

    def _combine(self, data, physics, anchor, monotonic=None):
        if self.method == "physics_only":
            return physics + self.anchor_weight * anchor
        if self.method == "data_only":
            return data
        total = data + self.alpha * physics
        return total + self.beta * monotonic if monotonic is not None else total

    def _loss(self, batch):
        zero = torch.zeros((), device=self.device)
        data = physics = monotonic = anchor = zero
        sizes: list[int] = []
        if self.method in ("data_only", "data_physics", "data_raw_physics"):
            data, monotonic, _ = calibration_data_loss(self.model.solution_u, batch["data"])
            sizes.append(len(batch["data"]["y1"]))
        if self.method in ("data_physics", "physics_only"):
            physics = calibration_physics_loss(
                self.model.solution_u,
                self.model.dynamical_F,
                batch["physics"],
                physics_scale=self.physics_scale,
            )
            sizes.append(len(batch["physics"]["x1"]))
        if self.method == "data_raw_physics":
            physics = calibration_raw_physics_loss(self.model.solution_u, batch["raw_physics"])
            sizes.append(len(batch["raw_physics"]["x1"]))
        if self.method == "physics_only":
            anchor = calibration_anchor_loss(
                self.model.solution_u, batch["anchor"], target_soh=self.anchor_soh,
            )
            sizes.append(len(batch["anchor"]["x1"]))
        total = self._combine(data, physics, anchor, monotonic)
        terms = {"data": data, "physics": physics, "monotonic": monotonic, "anchor": anchor}
        return total, terms, max(sizes, default=1)

    def training_step(self, batch, batch_idx):
        total, terms, batch_size = self._loss(batch)
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("postcalibration training loss is nonfinite")
        for name, value in {**terms, "total": total}.items():
            self.log(
                f"train/{name}_loss", value.detach(),
                on_step=False, on_epoch=True, batch_size=batch_size, sync_dist=True,
            )
        return total

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure=optimizer_closure)
        if isinstance(self.model.solution_u, (LUTKAN, CompactKAN)) and self.model.solution_u.bitwidth is not None:
            projection = project_codes_(self.model.solution_u)
            self.log(
                "train/projection_count", float(projection["projection_count"]),
                on_step=False, on_epoch=True, batch_size=1,
            )

    def on_validation_epoch_start(self):
        self._validation = {
            name: [0.0, 0] for name in ("endpoint1", "endpoint2", "physics", "anchor")
        }

    def _accumulate(self, name: str, total_value, count: int) -> None:
        self._validation[name][0] += total_value
        self._validation[name][1] += count

    def validation_step(self, batch, batch_idx):
        # 独立池长度可能不同，按各自样本数累加后再求均值。
        if self.method in ("data_only", "data_physics", "data_raw_physics") and "data" in batch:
            _, _, statistics = calibration_data_loss(self.model.solution_u, batch["data"])
            for end, (total, count) in enumerate(statistics, start=1):
                self._accumulate(f"endpoint{end}", total.detach(), count)
        if self.method in ("data_physics", "physics_only") and "physics" in batch:
            loss = calibration_physics_loss(
                self.model.solution_u,
                self.model.dynamical_F,
                batch["physics"],
                create_graph=False,
                physics_scale=self.physics_scale,
            )
            size = len(batch["physics"]["x1"])
            self._accumulate("physics", loss.detach() * size, size)
        if self.method == "data_raw_physics" and "raw_physics" in batch:
            loss = calibration_raw_physics_loss(self.model.solution_u, batch["raw_physics"])
            size = len(batch["raw_physics"]["x1"])
            self._accumulate("physics", loss.detach() * size, size)
        if self.method == "physics_only" and "anchor" in batch:
            loss = calibration_anchor_loss(
                self.model.solution_u, batch["anchor"], target_soh=self.anchor_soh,
            )
            size = len(batch["anchor"]["x1"])
            self._accumulate("anchor", loss.detach() * size, size)

    def on_validation_epoch_end(self):
        values = {}
        for name, (total, count) in self._validation.items():
            if count:
                values[name] = total / count
                self.log(f"val_{name}_loss", values[name], sync_dist=True)
        endpoints = [values[key] for key in ("endpoint1", "endpoint2") if key in values]
        if endpoints:
            values["data"] = sum(endpoints) / len(endpoints)
            self.log("val_data_loss", values["data"], sync_dist=True)
        if "endpoint1" in values:
            self.log("val/y/mse", values["endpoint1"], sync_dist=True)
        objective = self._combine(
            values.get("data", 0.0), values.get("physics", 0.0), values.get("anchor", 0.0),
        )
        if not bool(torch.isfinite(objective)):
            raise FloatingPointError("postcalibration validation objective is nonfinite")
        self.log("val_objective", objective, sync_dist=True)

    def configure_optimizers(self):
        optimizer = self._optimizer_factory(params=self.model.solution_u.parameters())
        if self._lr_schedule is None:
            return optimizer
        options = dict(self._lr_schedule)
        scheduler = options.pop("scheduler")(optimizer=optimizer)
        return [optimizer], [{"scheduler": scheduler, **options}]
