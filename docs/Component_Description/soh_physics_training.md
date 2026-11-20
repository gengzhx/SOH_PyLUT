# SOH PINN/PIKAN 物理训练

## 1. 职责与入口

`SOHPhysicsTask` 将相邻 pair 的监督、PDE 和标签引导单调约束接入
Lightning 手动优化；PINN 和 PIKAN 使用同一个 Task。
不实现单独 runner，不定义数据划分、实验矩阵或论文判定阈值。

| 路径 | 职责 |
| --- | --- |
| `src/soh_pylut/modeling/physics.py` | 配置注入解网络和动力学网络 |
| `src/soh_pylut/tasks/losses.py` | 输入自动微分和 pair 损失 |
| `src/soh_pylut/tasks/physics_task.py` | 单/双优化器、训练日志及 scheduler 推进 |
| `src/soh_pylut/tasks/metrics.py` | 所有基线共享的样本级回归指标 |
| `src/soh_pylut/tasks/schedulers.py` | 基于 PyTorch 原生调度器的 warmup/cosine 组合工厂 |
| `configs/task/soh_common.yaml` | 输出监督和 LR 调度的共享配置 |
| `configs/task/soh_physics.yaml` | 双优化器及损失权重 |
| `configs/model/soh_pinn.yaml`、`soh_pikan.yaml` | 两种网络组成 |
| `configs/training/soh_pinn.yaml`、`soh_pikan.yaml` | 正式训练配方；小规模验证通过 overrides 表达 |

公共训练机制见 [run_train](../Module_Description/run_train.md)，数据、网络、
综合评价和最小用法见 [SOH 六模型](soh_models.md)，不在本文复制完整配置。

## 2. 输入与物理计算

每个 batch 包含 `x1/x2[B,17]`、`y1/y2[B,1]`。
输入前 16 维为健康特征 h，末维为归一化循环坐标 t，记 z=(h,t)。

解网络 S 输出 u，动力学网络 F 的输入是 z、u、输入对 h 的导数拼接：

$$u=S(z),\qquad u_x=\nabla_hu,\qquad u_t=\frac{\partial u}{\partial t}$$
$$F=F_\theta([z,u,u_x]),\qquad f=u_t-F$$

`physics_outputs(solution, dynamics, features)` 返回：

| 键 | shape | 含义 |
| --- | --- | --- |
| `u` | `[B,1]` | 解网络 SOH 预测 |
| `u_x` | `[B,16]` | 对健康特征的输入导数 |
| `u_t` | `[B,1]` | 对归一化循环坐标的偏导 |
| `F` | `[B,1]` | 34 维拼接输入的动力学预测 |
| `f` | `[B,1]` | PDE 残差 |

输入被复制为 requires_grad Tensor，`create_graph=True` 保留导数到解网络
参数的图。动力学输入中的 u、u_x 不 detach，因此 PDE 同时训练两个网络。
函数局部启用梯度，可在外层 `no_grad` 中使用，但不用于 `inference_mode`。

该 t 不是实际设备循环号或物理时间；不除以 `cycle_index2-cycle_index1`，
不增加未定义的归一化逆变换。这是参考采用的学习型动力学约束，
不能直接解释为有物理时间单位的退化速率。

## 3. 损失与归约

两个端点分别计算物理输出：

$$L_{\mathrm{data}}=\frac12\operatorname{MSE}(u_1,y_1)+\frac12\operatorname{MSE}(u_2,y_2)$$
$$L_{\mathrm{pde}}=\frac12\operatorname{mean}(f_1^2)+\frac12\operatorname{mean}(f_2^2)$$
$$L_{\mathrm{mono}}=\sum\operatorname{ReLU}((u_2-u_1)(y_1-y_2))$$
$$L=L_{\mathrm{data}}+\alpha L_{\mathrm{pde}}+\beta L_{\mathrm{mono}}$$

`physics_pair_loss` 返回总损失、data/pde/monotonic 分项和同次计算的 u1。
标签差引导项保留 sum，而不是 batch mean，因此其量级依赖批大小。
不能为了“统一尺度”静默改变归约或在改变批大小后宣称训练目标完全等效。
alpha/beta 为配置参数。49 组权重搜索、参数冻结与独立训练由
[正式基线实验](baseline_experiment.md) 组织，不在 Task 内实现。

训练日志 `train_loss` 是物理总损失，`train/data_loss`、
`train/pde_loss`、`train/monotonic_loss` 为各分项。
`train/y/loss` 和 train/y 的四个回归指标只评价当前端点 u1/y1，
不是两个端点的混合数据损失。epoch 级分项日志按实际 batch 大小聚合，
不是全数据一次性重新求和的单调项。

## 4. 优化与学习率

Task 的 `optimizer` 是 `solution`、`dynamics` 两个 `_partial_` 工厂的映射，
分别只接收对应网络的参数；优化参数仍归 Task 配置所有。
`dynamics: null` 时只创建解网络优化器，并将 DDMM 参数冻结；
DDMM 前向仍参与自动微分，不能用 `no_grad` 切断到解网络的物理梯度。
模型容器也支持 `freeze_dynamics=true`，使紧凑/LUT 资产重建时保留冻结语义。
基础模型默认不冻结；剪枝微调已归 [后校准组件](lut_postcalibration.md)，
使用独立的后校准 Task 与数据权限视图，公共物理计算仍复用本组件。
`lr_schedule` 只绑定解网络优化器。

每个训练 batch：

1. 对两个优化器清梯度。
2. 计算两个端点的共同物理损失。
3. 调用一次 `manual_backward`。
4. 分别更新解网络、动力学网络。
5. 用同次前向 u1 更新当前端点指标，不因日志再执行一次 Dropout 前向。

手动优化下，scheduler 在 `on_train_epoch_end` 显式推进一次。
普通监督模型由 Lightning 自动推进同一个 scheduler；不在两条路径重复 step。
checkpoint 由 Lightning 保存完整网络、实际使用的一个或两个 optimizer、scheduler 和 callback 状态，
仍使用框架的 `<run_dir>/checkpoints/*.ckpt` 恢复接口。

`build_warmup_cosine_lr` 使用 PyTorch 原生 `LinearLR`、`CosineAnnealingLR` 与 `SequentialLR`
组合实现线性 warmup 与余弦退火，预算来自配置而不是早停后的实际 epoch 数。
optimizer 初始 `lr` 设为峰值学习率，从 `warmup_lr` 线性升至峰值后余弦衰减至 `final_lr`；
当 `total_epochs <= warmup_epochs`（如缩减预算验证）时仅返回 `LinearLR`，避免退火区间长度非正。

剪枝微调使用独立 `build_pruning_lr` 工厂，保留 R32 的 `max(epoch-1,0)` 索引，
不把基础模型学习率简单乘常数后假定逐 epoch 轨迹相同。

## 5. 验证、测试和模型选择

验证和测试继承 `SupervisedTask` 的普通预测路径，只调用 solution_u 并使用
x1/y1。没有物理导数需求，不必全局关闭 Trainer 的 inference mode。
DDMM 虽不参与推理，仍保存在物理模型 checkpoint 中。

主 checkpoint 和早停都监控验证预测 MSE，不使用训练物理总损失。
早停采用严格改善：普通模型第 11 次连续未改善停止，物理模型第 21 次停止。
不要将参考的 counter > threshold 直接当作相同数值的 Lightning patience。

最佳模型的 MAE/MAPE/MSE/RMSE 通过独立 checkpoint 评价重算，
不直接读取最后一轮 fit 指标。关闭 post-fit Test 不代表 Reader 没加载 Test；
严格的访问封存不在本组件范围内。

## 6. 验证与已知限制

已验证：

- 解析函数的一阶输入导数、34 维拼接和 PDE 残差。
- data/PDE 的均值归约与单调项 sum 归约。
- PINN/PIKAN 的 PDE 梯度均到达解网络和动力学网络。
- KAN 输入一二阶导数的数值核对。
- 原生 warmup/cosine 全预算数值轨迹与 `SequentialLR` 状态恢复。
- HUST fixture 的真实手动优化、两个 optimizer 的状态和完整 epoch 边界续训。
- 物理模型在默认推理模式下完成验证、fixture 测试及 best checkpoint 重载。
- 冻结 DDMM 的紧凑解网络单优化器训练、物理梯度及标准 epoch 边界恢复，
  见 `test_compression.py`、`test_compression_workflow.py`。

测试位于 `src/soh_pylut/tests/test_soh_physics.py` 及
`test_soh_baseline_models.py`、`test_soh_baseline_training.py`。
完整测试命令见 [六模型文档](soh_models.md)。

已通过真实 HUST 单 GPU float32 的缩减搜索与独立训练路径，
详见 [正式基线实验](baseline_experiment.md)。
尚未验证正式收敛、最优 alpha/beta、跨数据集效果、多卡、混合精度、
梯度累积或 mid-epoch 精确续训。不要仅在 Trainer 中增加梯度累积/裁剪选项，
就假设手动优化 Task 会自动遵守自动优化的全部策略。
