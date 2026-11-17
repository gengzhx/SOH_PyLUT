"""通过 Lightning 手动优化接入 PINN/PIKAN，不建立另一套训练主干。"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from torch import Tensor, nn
from torch.optim import Optimizer

from soh_pylut.tasks.objectives import OutputObjective
from soh_pylut.tasks.supervised_task import SupervisedTask

from .losses import physics_pair_loss


class SOHPhysicsTask(SupervisedTask):
    """pair 物理训练；验证和测试继承普通 x1/y1 回归路径。

    model 暴露 solution_u/dynamical_F，optimizer 是 solution/dynamics
    两个工厂的映射。dynamics=null 时冻结 DDMM 并只创建解网络优化器。
    lr_schedule 只绑定解网络优化器。
    """

    def __init__(
        self,
        model: nn.Module,
        outputs: Sequence[OutputObjective],
        optimizer: Mapping[str, Callable[..., Optimizer] | None],
        alpha: float,
        beta: float,
        lr_schedule: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            model=model, outputs=outputs,
            optimizer=optimizer["solution"], lr_schedule=lr_schedule,
        )
        self.automatic_optimization = False
        self._dynamic_optimizer_factory = optimizer["dynamics"]
        if self._dynamic_optimizer_factory is None:
            # 冻结参数不等于 no_grad：物理损失仍须经过 DDMM 反传至解网络。
            self.model.dynamical_F.requires_grad_(False)
        self.alpha = alpha
        self.beta = beta

    def training_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> Tensor:
        """共同反向一次后更新配置允许的网络；指标使用同次物理前向的 u1。"""
        optimizers = self.optimizers()
        active = (optimizers,) if self._dynamic_optimizer_factory is None else tuple(optimizers)
        for optimizer in active:
            optimizer.zero_grad()
        loss, components, current = physics_pair_loss(
            self.model.solution_u, self.model.dynamical_F, batch,
            alpha=self.alpha, beta=self.beta,
        )
        self.manual_backward(loss)
        for optimizer in active:
            optimizer.step()

        options = {
            "on_step": False, "on_epoch": True,
            "batch_size": batch["y1"].shape[0], "sync_dist": True,
        }
        for objective in self.outputs:
            output_loss, metrics = objective(
                {self.model.output_key: current}, batch, stage="train"
            )
            self.log(f"train/{objective.name}/loss", output_loss.detach(), **options)
            for name, metric in metrics.items():
                self.log(f"train/{objective.name}/{name}", metric, **options)
        for name, value in components.items():
            self.log(f"train/{name}_loss", value.detach(), **options)
        self.log("train_loss", loss.detach(), prog_bar=True, **options)
        return loss.detach()

    def configure_optimizers(self) -> Any:
        """只为实际更新的网络创建优化器，支持标准 Lightning checkpoint。"""
        solution = self._optimizer_factory(params=self.model.solution_u.parameters())
        optimizers = [solution]
        if self._dynamic_optimizer_factory is not None:
            optimizers.append(self._dynamic_optimizer_factory(
                params=self.model.dynamical_F.parameters()
            ))
        if self._lr_schedule is None:
            return optimizers
        options = dict(self._lr_schedule)
        scheduler = options.pop("scheduler")(optimizer=solution)
        return optimizers, [{"scheduler": scheduler, **options}]

    def on_train_epoch_end(self) -> None:
        """手动优化不由 Lightning 自动推进 scheduler，每轮显式推进一次。"""
        if self._lr_schedule is not None:
            self.lr_schedulers().step()
