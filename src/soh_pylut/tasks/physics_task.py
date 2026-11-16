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
    两个工厂的映射。lr_schedule 只绑定解网络优化器。
    """

    def __init__(
        self,
        model: nn.Module,
        outputs: Sequence[OutputObjective],
        optimizer: Mapping[str, Callable[..., Optimizer]],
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
        self.alpha = alpha
        self.beta = beta

    def training_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> Tensor:
        """共同反向一次后更新两个网络；指标使用同次物理前向的 u1。"""
        solution_optimizer, dynamics_optimizer = self.optimizers()
        solution_optimizer.zero_grad()
        dynamics_optimizer.zero_grad()
        loss, components, current = physics_pair_loss(
            self.model.solution_u, self.model.dynamical_F, batch,
            alpha=self.alpha, beta=self.beta,
        )
        self.manual_backward(loss)
        solution_optimizer.step()
        dynamics_optimizer.step()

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
        """保存两个优化器与解网络 scheduler，支持标准 Lightning checkpoint。"""
        solution = self._optimizer_factory(params=self.model.solution_u.parameters())
        dynamics = self._dynamic_optimizer_factory(
            params=self.model.dynamical_F.parameters()
        )
        if self._lr_schedule is None:
            return [solution, dynamics]
        options = dict(self._lr_schedule)
        scheduler = options.pop("scheduler")(optimizer=solution)
        return [solution, dynamics], [{"scheduler": scheduler, **options}]

    def on_train_epoch_end(self) -> None:
        """手动优化不由 Lightning 自动推进 scheduler，每轮显式推进一次。"""
        if self._lr_schedule is not None:
            self.lr_schedulers().step()
