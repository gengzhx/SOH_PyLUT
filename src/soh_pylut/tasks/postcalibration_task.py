"""连续剪枝模型与量化 LUT 的后校准；训练循环由公共 Lightning runner 拥有。"""

from collections.abc import Callable, Mapping
from pathlib import Path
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
    """双端点授权 MSE；两端均有标签时严格采用各一半的均值。"""
    current = solution(batch["x1"])
    following = solution(batch["x2"])
    terms = [
        (prediction[batch[f"mask{end}"]] - batch[f"y{end}"][batch[f"mask{end}"]]).square().mean()
        for end, prediction in ((1, current), (2, following))
        if bool(batch[f"mask{end}"].any())
    ]
    loss = torch.stack(terms).mean()
    both = batch["mask1"] & batch["mask2"]
    monotonic = torch.relu(
        (following[both] - current[both]) * (batch["y1"][both] - batch["y2"][both])
    ).sum()
    statistics = [
        (
            (prediction[batch[f"mask{end}"]] - batch[f"y{end}"][batch[f"mask{end}"]]).square().sum(),
            int(batch[f"mask{end}"].sum()),
        )
        for end, prediction in ((1, current), (2, following))
    ]
    return loss, monotonic, current, statistics


def calibration_physics_loss(solution, dynamics, batch, *, create_graph=True):
    """冻结 DDMM 的双端点 PDE 残差；输入导数保留到解网络的计算图。"""
    count = len(batch["x1"])
    outputs = physics_outputs(
        solution, dynamics, torch.cat((batch["x1"], batch["x2"])), create_graph=create_graph,
    )
    return 0.5 * (
        outputs["f"][:count].square().mean() + outputs["f"][count:].square().mean()
    )


def calibration_anchor_loss(solution, anchors, *, target_soh: float = 1.0):
    """每块电池一个固定早期输入，对 SOH 先验计算等权 MSE，不消费测量标签。"""
    return (solution(anchors["x1"]) - target_soh).square().mean()


class SOHPostCalibrationTask(LightningModule):
    """单优化器后校准；物理方法的验证也求输入导数，需 inference_mode=false。

    pruning_reference 保留原剪枝 loss/验证 x1 MSE/不裁剪语义；
    recovery 按方法自身验证目标选模，量化后逐步投影 q_latent。
    """

    def __init__(
        self, model: nn.Module, method: str, optimizer: Callable[..., Optimizer],
        alpha: float = 0.001, beta: float = 0.0, profile: str = "recovery",
        monitor: str = "val_objective", gradient_clip_norm: float | None = 100.0,
        lr_schedule: Mapping[str, Any] | None = None,
        anchor_soh: float = 1.0, anchor_weight: float = 1.0,
    ):
        super().__init__()
        solution = model.solution_u
        if not isinstance(solution, CompactKAN) and not (
            isinstance(solution, LUTKAN) and solution.bitwidth in (4, 8, 16)
        ):
            raise ValueError("postcalibration trains compact models or B4/B8/B16 LUTs, not Float tables")
        if method not in ("data_only", "data_physics", "physics_only", "physics_anchor"):
            raise ValueError(f"unsupported training method: {method}")
        if profile not in ("recovery", "pruning_reference"):
            raise ValueError(f"unknown calibration profile: {profile}")
        if profile == "pruning_reference" and not isinstance(solution, CompactKAN):
            raise ValueError("pruning_reference requires a compact model")
        if method in ("physics_only", "physics_anchor") and beta:
            raise ValueError("label-guided monotonic loss is not authorized for zero-label methods")
        self.model = model
        self.method, self.profile, self.monitor = method, profile, monitor
        self.alpha, self.beta = alpha, beta
        self.anchor_soh, self.anchor_weight = anchor_soh, anchor_weight
        self.gradient_clip_norm = gradient_clip_norm
        self._optimizer_factory, self._lr_schedule = optimizer, lr_schedule
        self.model.dynamical_F.requires_grad_(False)
        self.automatic_optimization = False
        self._restored_views = None

    def forward(self, batch):
        return self.model(batch)

    def on_fit_start(self):
        """保存授权来源，并禁止在改变数据或预算后冒充原训练恢复。"""
        data = self.trainer.datamodule
        if data.method != self.method:
            raise ValueError("Task and DataModule calibration methods differ")
        if self._restored_views is not None and self._restored_views != data.manifests:
            raise ValueError("checkpoint data views differ from the requested calibration")
        data.export_views(Path(self.trainer.default_root_dir) / "data_views")

    def on_train_epoch_start(self):
        self.trainer.datamodule.datasets["train"].set_epoch(self.current_epoch)
        if self.profile == "recovery":
            self.model.dynamical_F.eval()

    def _loss(self, batch):
        zero = next(self.model.solution_u.parameters()).new_zeros(())
        data = physics = monotonic = zero
        current = None
        if "data" in batch:
            data, monotonic, current, _ = calibration_data_loss(self.model.solution_u, batch["data"])
        if "physics" in batch:
            physics = calibration_physics_loss(
                self.model.solution_u, self.model.dynamical_F, batch["physics"],
            )
        terms = {"data": data, "physics": physics, "monotonic": monotonic}
        if self.method == "physics_anchor":
            anchor = calibration_anchor_loss(
                self.model.solution_u, batch["anchor"], target_soh=self.anchor_soh,
            )
            terms["anchor"] = anchor
            total = physics + self.anchor_weight * anchor
        elif self.method == "physics_only":
            total = physics
        elif self.method == "data_only":
            total = data
        else:
            total = data + self.alpha * physics + self.beta * monotonic
        return total, terms, current

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        optimizer.zero_grad()
        total, terms, _ = self._loss(batch)
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("postcalibration training loss is nonfinite")
        self.manual_backward(total)
        if self.gradient_clip_norm is not None:
            self.clip_gradients(
                optimizer, gradient_clip_val=self.gradient_clip_norm,
                gradient_clip_algorithm="norm",
            )
        optimizer.step()
        if isinstance(self.model.solution_u, LUTKAN):
            projection = project_codes_(self.model.solution_u)
            self.log("train/projection_count", float(projection["projection_count"]), batch_size=1)
        for name, value in {**terms, "total": total}.items():
            self.log(f"train/{name}_loss", value.detach(), on_step=False, on_epoch=True, batch_size=1)
        return total.detach()

    def on_validation_epoch_start(self):
        self._validation = {
            name: [0.0, 0] for name in ("endpoint1", "endpoint2", "physics")
        }
        if self.method == "physics_anchor":
            self._validation["anchor"] = [0.0, 0]

    def validation_step(self, batch, batch_idx):
        # 独立池可能长度不同，不能按共同 batch 数平均两个不同分母的目标。
        if "data" in batch:
            _, _, _, statistics = calibration_data_loss(self.model.solution_u, batch["data"])
            for end, (total, count) in enumerate(statistics, start=1):
                self._validation[f"endpoint{end}"][0] += total.detach()
                self._validation[f"endpoint{end}"][1] += count
        if "physics" in batch:
            loss = calibration_physics_loss(
                self.model.solution_u, self.model.dynamical_F, batch["physics"], create_graph=False,
            )
            size = len(batch["physics"]["x1"])
            self._validation["physics"][0] += loss.detach() * size
            self._validation["physics"][1] += size
        if self.method == "physics_anchor" and "anchor" in batch:
            loss = calibration_anchor_loss(
                self.model.solution_u, batch["anchor"], target_soh=self.anchor_soh,
            )
            size = len(batch["anchor"]["x1"])
            self._validation["anchor"][0] += loss.detach() * size
            self._validation["anchor"][1] += size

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
        if self.monitor == "val/y/mse" and "endpoint1" not in values:
            raise ValueError("the selected validation view has no authorized x1 labels")
        objective = (
            values["physics"] + self.anchor_weight * values["anchor"] if self.method == "physics_anchor"
            else values["physics"] if self.method == "physics_only"
            else values["data"] if self.method == "data_only"
            else values["data"] + self.alpha * values["physics"]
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

    def on_train_epoch_end(self):
        if self._lr_schedule is not None:
            self.lr_schedulers().step()

    def _objective_definition(self):
        objective = {
            "method": self.method, "profile": self.profile, "alpha": self.alpha,
            "beta": self.beta, "monitor": self.monitor,
        }
        if self.method == "physics_anchor":
            objective.update({"anchor_soh": self.anchor_soh, "anchor_weight": self.anchor_weight})
        return objective

    def on_save_checkpoint(self, checkpoint):
        checkpoint["calibration_source_sha256"] = getattr(self.model, "_source_asset_sha256", None)
        checkpoint["calibration_views"] = self.trainer.datamodule.manifests
        checkpoint["calibration_objective"] = self._objective_definition()

    def on_load_checkpoint(self, checkpoint):
        if checkpoint["calibration_source_sha256"] != getattr(self.model, "_source_asset_sha256", None):
            raise ValueError("checkpoint source asset differs from the requested calibration")
        self._restored_views = checkpoint["calibration_views"]
        if checkpoint["calibration_objective"] != self._objective_definition():
            raise ValueError("checkpoint calibration objective differs from the requested task")
