# run_train：单次训练主干与新任务开发参考

## 1. 文档目的与职责边界

本文说明单次训练的执行流程、组件接口及新深度学习任务的开发方式，供 Agent 开发、配置和验证新任务时参考。

`run_train` 是单次训练的统一编排入口。HPO 和实验矩阵应生成训练配置、调用该入口并消费结果，而不是复制另一套训练流程。

普通任务差异通过配置和可替换组件表达，不在公共 runner 中增加具体任务分支。

职责划分：

| 层级                                        | 负责                             |
| ------------------------------------------- | -------------------------------- |
| CLI / Hydra                                 | 配置选择、组合、覆盖及插值解析   |
| run_train                                   | 组织一次训练、可选测试和结果保存 |
| DataModule / Dataset / Transform / Collator | 数据读取、样本处理和组批         |
| Model                                       | 模型预测                         |
| Task / Objective / Loss / Metric            | 监督、评估和优化                 |
| Trainer / Callback                          | Lightning 生命周期与训练事件     |
| Tracking                                    | 外部日志会话、Logger 和产物上传  |
| Runtime                                     | 路径、上下文及轻量结果           |

本文描述当前源码行为，不表示所有配置组合、设备和扩展任务均已完成端到端验证。

相关文档：

- [模板框架架构](../../ARCHITECTURE.md)
- [配置开发参考](configuration.md)
- [数据构建与读取](data_build.md)
- [超参数搜索开发参考](run_hpo.md)

## 2. 主要源码位置

以下路径均相对于仓库根目录：

| 路径                                           | 主要职责                                |
| ---------------------------------------------- | --------------------------------------- |
| `src/soh_pylut/cli.py`                     | 组合配置并分发操作                      |
| `src/soh_pylut/runners/train.py`           | 单次训练编排                            |
| `src/soh_pylut/runners/components.py`      | 实例化 DataModule、Model、Task          |
| `src/soh_pylut/runners/trainer_factory.py` | 构建 Trainer 和 Callback                |
| `src/soh_pylut/runners/lightning_state.py` | 提取指标、checkpoint 选择结果及中断状态 |
| `src/soh_pylut/runtime/`                   | 上下文、路径和结果保存                  |
| `src/soh_pylut/tracking/mlflow.py`         | MLflow Logger 和 tracking 作用域        |
| `src/soh_pylut/data/`                      | 训练阶段的数据组件                      |
| `src/soh_pylut/modeling/`                  | 预测模型                                |
| `src/soh_pylut/tasks/`                     | Task、输出监督目标和组合损失            |

## 3. 入口、配置与上下文

统一入口：

```python
run_train(cfg, context=None, *, callbacks=()) -> TrainResult
```

参数含义：

| 参数          | 含义                                            |
| ------------- | ----------------------------------------------- |
| `cfg`       | 已完成组合与插值解析的训练配置字典              |
| `context`   | `RepositoryContext`，表达仓库根目录及路径策略 |
| `callbacks` | 调用方额外注入的 Callback 实例序列              |

CLI 会将 Hydra 配置转换为普通 Python 字典，再调用 runner。此时 `_target_` 等内容仍然是组件声明，不代表组件已经实例化。

Python 调用方应自行完成配置组合和解析，不能将未组合的单个 YAML 文件当作完整训练配置。

需要区分两个上下文：

- `RepositoryContext`：由调用方提供，描述仓库和路径边界。
- `RunContext`：由 `prepare_run()` 在此次调用中生成，描述实际运行目录及恢复训练的 checkpoint 输入路径。

上下文不是第二份训练配置，不应重复保存模型结构、学习率或训练规模。

## 4. 单次训练的执行流程

```text
准备 RunContext
    → 设置随机 seed
    → 打开 tracking 作用域
        → 构建 DataModule
        → 构建 Model
        → 构建 Task，并注入 Model
        → 构建 Trainer、Callback，并注入 Logger
        → trainer.fit()
        → 检查中断状态
        → 保存 fit 指标快照和 checkpoint 选择结果
        → 按配置加载 best checkpoint 执行 test
        → 汇总 TrainResult
        → 保存本地结果
        → 记录 tracking 摘要和产物
    → 正常结束 tracking
    → 返回结果
```

### 4.1 准备运行目录

`prepare_run()` 返回：

```python
RunContext(
    root=...,
    path=...,
    checkpoint_path=...,
)
```

未指定 `run.ckpt_path` 时，新建目录：

```text
<run.path>/<run.experiment>/<UTC时间戳>-<短UUID>/
```

指定 `run.ckpt_path` 时，当前路径契约要求 checkpoint 位于：

```text
<原运行目录>/checkpoints/<文件名>.ckpt
```

续训沿用原运行目录。

`RunContext.checkpoint_path` 是传给 `trainer.fit(ckpt_path=...)` 的恢复输入，不是新 checkpoint 的保存目录。

当前 CLI 中，`run.path` 和非空的 `run.ckpt_path` 必须使用仓库相对路径，解析后的路径受到仓库 `runs/` 范围约束；即使绝对路径位于该范围内，CLI 也不接受绝对路径输入。
`TrainResult.run_dir` 及默认 checkpoint 路径为绝对路径，复制到 CLI 续训参数前需转换为仓库相对路径。
例如，将 `RUN_ID` 替换为原训练运行标识后：

```bash
uv run dltrain --config-name=training/synthetic_mlp run.ckpt_path=runs/synthetic_mlp/RUN_ID/checkpoints/last.ckpt
```

Python 调用可通过 `RepositoryContext` 控制是否接受绝对路径，但不会取消 `runs/` 范围约束。

runner 不自动搜索 checkpoint，也不根据已有结果文件自动跳过训练。

### 4.2 设置随机 seed

组件构建前调用：

```python
seed_everything(cfg["run"]["seed"], workers=True)
```

这样可以控制模型初始化、采样等随机过程，并启用 Lightning 的 worker 随机种子处理机制。

设置 seed 不等于保证所有设备、算子及并行方式都完全确定。严格复现还需要控制依赖版本、数据版本、确定性算法及执行环境。

### 4.3 训练和测试

训练由 Lightning 驱动：

```python
trainer.fit(
    task,
    datamodule=datamodule,
    ckpt_path=run.checkpoint_path,
)
```

runner 不自行实现 epoch、batch、反向传播和优化循环。

fit 结束后，先保存指标快照，再根据：

```yaml
execution:
  post_fit_test: true
```

决定是否测试。

当前 `configs/train.yaml` 和 SOH 正式配方默认关闭该开关，由基线 workflow
冻结全部候选后统一评价；上例表示显式启用单次训练后的测试。

启用测试时必须加载主选择 Callback 产生的 best checkpoint，不能静默退回当前内存权重。测试没有结果或最佳 checkpoint 不存在时，调用失败。

## 5. 组件实例化与 Trainer 构建

### 5.1 DataModule、Model 和 Task

`components.py` 使用 Hydra 实例化配置：

| 构建入口               | 返回对象                | 注入内容         |
| ---------------------- | ----------------------- | ---------------- |
| `build_datamodule()` | `LightningDataModule` | 解析后的数据目录 |
| `build_model()`      | `nn.Module`           | 模型构造参数     |
| `build_task()`       | `LightningModule`     | 已构建的模型     |

Hydra 默认递归构建子组件。声明 `_partial_: true` 的组件会保留为工厂，等待生命周期内补充参数。

典型情况：

- Dataset 工厂等待 split 数据和 transform。
- Transform 工厂等待已保存的 statistics。
- Optimizer 工厂等待可训练参数。
- Scheduler 工厂等待 optimizer。

不要在下游重复实例化已经由 Hydra 创建好的对象。

### 5.2 Trainer 参数归属

`build_trainer()` 的输入分工如下：

| 输入              | 用途                                 |
| ----------------- | ------------------------------------ |
| `trainer_cfg`   | epoch 数、日志频率等 Trainer 参数    |
| `runtime_cfg`   | 提取 accelerator、devices、precision |
| `callbacks_cfg` | 配置中的具名 Callback 映射           |
| `run`           | 默认运行目录及 checkpoint 目录       |
| `logger`        | tracking 提供的 Logger，或 `False` |
| `callbacks`     | 调用方额外注入的 Callback 实例       |

不能将整个 runtime 配置传给 Trainer，因为其中还包含 DataLoader 资源参数。

Logger 由 tracking 创建，Trainer factory 只负责注入。运行目录由 Runtime 创建，Trainer factory 不重新分配目录。

返回值为：

```python
TrainerBundle(
    trainer=...,
    selection_checkpoint=...,
)
```

### 5.3 Callback 与主 ModelCheckpoint

`_build_configured_callbacks()` 会：

1. 实例化配置中的所有 Callback。
2. 为未显式设置 `dirpath` 的 ModelCheckpoint 注入当前运行的 `checkpoints/`。
3. 将配置中唯一的 ModelCheckpoint 作为主选择 Callback。
4. 配置中出现多个 ModelCheckpoint 时抛出异常。

注意：

- 多个不同类型的 Callback 可以同时使用。
- 配置键 `model_checkpoint` 没有特殊选择作用，识别依据是实例类型。
- 当前没有“显式指定主 Callback 名称”的配置机制。
- 运行时额外注入的 Callback 会参与 Trainer 执行，但不会自动成为主选择 Callback。
- 更改监控指标时，需要同步检查 Callback 的 `monitor` 和 `mode`。

显式配置的 `dirpath` 会被保留，不再使用默认的运行级 checkpoint 目录。
重复训练或 HPO trial 若共用同一 `dirpath`，可能发生文件覆盖或产物混淆；通常应保留默认隔离策略，或显式提供独立目录。

不要依赖 Lightning 自动创建的 checkpoint callback 来获得框架管理的主选择结果。

## 6. 数据组件开发

训练阶段只读取已经构建的数据版本，不重新划分数据，也不重新拟合统计量。

当前调用关系：

```text
数据版本
    → Adapter.read_dataset()
    → Dataset
    → Dataset.__getitem__()
    → 样本 Transform
    → Collator
    → batch
```

### 6.1 DataModule

当前 `TemplateDataModule` 接收：

```text
dataset_root、dataset、dataloader、transform、collate
```

其中：

- `dataset` 是 Dataset 工厂。
- `transform` 是 Transform 工厂或 `None`。
- `collate` 是已经实例化的批处理器或 `None`。

`setup()` 首次执行时：

1. 读取 `dataset.yaml`。
2. 根据其中的 `build_config.adapter` 还原 Adapter。
3. 调用 `read_dataset()`。
4. 使用 statistics 构建 transform。
5. 构建并缓存各 split 的 Dataset。

使用该 DataModule 时，Reader 应返回类似结构：

```python
{
    "split": {
        "train": ...,
        "val": ...,
        "test": ...,
    },
    "statistics": {...},
    "manifest": {...},
}
```

当前实现一次读取并构建三个划分，后续 fit、validate、test 复用结果。大型数据或特殊数据生命周期可以替换 Reader、Dataset 或 DataModule，不必修改 runner。

DataModule 的生命周期由 Trainer 驱动，不需要在公共 runner 中手动调用 setup。

### 6.2 Dataset

自定义 map-style Dataset 通常继承 `torch.utils.data.Dataset`，实现：

- `__len__()`：返回样本数量。
- `__getitem__(index)`：返回单个样本。

当前 SyntheticDataset 将数组转换为：

| 字段          | 单个样本形状 | 类型           |
| ------------- | ------------ | -------------- |
| `x`         | `[特征数]` | float32 Tensor |
| `y`         | `[1]`      | float32 Tensor |
| `sample_id` | 标量         | int64 Tensor   |

标签保留 `[1]`，使组批后的标签为 `[B, 1]`，避免与模型预测发生意外广播。

单个样本取出后，调用已经构建好的 transform：

```python
sample = self.transform(sample)
```

不要在 `__getitem__()` 中反复创建整个变换流水线。

### 6.3 可配置的 Transform 流水线

当前配置示例：

```yaml
transform:
  _target_: soh_pylut.data.transforms.build_feature_transforms
  _partial_: true
  _recursive_: false

  transforms:
    - _target_: soh_pylut.data.transforms.StandardizeFeatures
      use_statistics: true
```

工作方式：

1. 根级 `_partial_: true` 保留工厂，等待 statistics。
2. `_recursive_: false` 暂缓子变换的构建。
3. DataModule.setup 向工厂传入 statistics。
4. 工厂按列表顺序实例化变换。
5. 声明 `use_statistics: true` 的变换获得统计量。
6. 工厂返回 Compose 实例。
7. Dataset 取样时执行 Compose，而不是再次调用构建工厂。

Compose 和各个变换通过 `__call__()` 接收、返回样本。每一步输出作为下一步输入，因此列表顺序具有实际语义。

新增变换应先实现对应函数或可调用类，再在列表中增删或调整顺序。函数型变换若需要保留 sample 参数等待调用，可以用 `_partial_: true` 绑定其他参数。

当前三个划分共用同一个 transform 实例。确定性预处理可以这样复用；随机训练增强通常需要分别配置训练和评估流水线，不能直接应用于所有划分。

### 6.4 DataLoader 与 Collator

DataLoader 根据采样索引调用 Dataset 获取样本，再将一批样本交给 `collate_fn`。

不是 collate_fn 自己调用 Dataset.__getitem__。

在当前自动组批模式下：

```text
多个单样本 → collate_fn(samples) → 一个 batch
```

默认 `default_collate` 递归处理字典、序列和 Tensor 等结构，将对应字段组合成 batch。当前 DictCollator 复用该机制，并控制是否保留 sample_id。

变长序列、图数据或自定义对象可能需要 padding、mask、拼接或专用批对象。

开发要求：

- 输出结构应与 Model 和 Task 的输入约定一致。
- 常规数据加载流程中，保持 Collator 在 CPU 上工作，不在 worker 中移动数据到 GPU。
- 设备迁移交给 Lightning；特殊批对象可适配迁移接口或 Task 的迁移钩子。
- 在语义正确的前提下使用 stack、cat 等批量操作，避免逐元素 Python 复制。
- 变长数据不能仅靠 stack 解决，需要明确 padding、mask 或拼接规则。

## 7. Model 开发

Model 是普通的 `torch.nn.Module`，不需要继承 LightningModule。

通常在 `__init__()` 中注册网络层，在 `forward()` 中定义预测逻辑。层集合应使用 ModuleList、ModuleDict 等注册容器，而不是仅存入普通 Python 列表。

当前 SupervisedTask 约定：

```python
predictions = model(batch)
```

模型返回预测字典，例如：

```python
{
    "y": prediction_tensor,
}
```

当前 MLP 根据配置中的 input_key 读取特征，根据 output_key 返回预测。

`modeling/adapters.py` 的 `BatchInputAdapter(network, input_key, output_key)`
可复用该字典边界：内部 network 只接收 Tensor，适配器取指定 batch 字段，
并将 Tensor 预测包装为指定输出键。适配器不计算 loss 或定义监督目标。
具体使用实例见 [SOH 六模型](../Component_Description/soh_models.md)。

新模型必须满足所选 Task 的输入输出接口。不匹配时，应通过模型 Adapter 或替换 Task 解决，不在 runner 中添加模型专属分支。

Lightning 管理常规训练、验证和测试阶段的 train/eval 状态切换。Model 不负责：

- 优化器和 scheduler。
- training_step 等训练步骤。
- MLflow 会话。
- 运行目录和结果保存。

## 8. Task、Objective、Loss 与 Metric

### 8.1 Task 的职责

Task 是 `LightningModule`，负责连接模型、监督目标和优化过程。

当前 SupervisedTask 实现：

- `forward()`：调用模型并返回完整预测字典。
- `training_step()`：返回用于自动优化的总 loss。
- `validation_step()`：执行验证计算和记录。
- `test_step()`：执行测试计算和记录。
- `configure_optimizers()`：创建优化器和 scheduler。

这些是当前实现采用的方法集合，不应理解为所有 LightningModule 都必须重写完全相同的方法。

### 8.2 _shared_step

训练、验证、测试共享以下计算：

```text
模型预测
    → 获取实际 batch 大小
    → 调用各 OutputObjective
    → 记录输出级 loss 和 metrics
    → 加权汇总总 loss
    → 记录阶段总 loss
```

共享计算放在 `_shared_step()`，避免三个阶段复制业务逻辑。阶段差异通过 stage 选择对应指标状态和日志名称。

当前要求：

- outputs 非空。
- 各 Objective 的 name 唯一，避免日志键冲突。
- loss_fn 返回 batch 均值标量。
- 各监督目标具有与当前 batch 一致的首维。

对于节点级、图级或其他不同统计单位的输出，需要另外设计损失归一化及日志权重，不能机械套用第一个标签的首维。

### 8.3 OutputObjective

一个 OutputObjective 对应一项被监督的预测输出，而不是任意一个损失项。

| 字段        | 含义                           |
| ----------- | ------------------------------ |
| name        | 预测字典中的输出键             |
| target      | batch 中的标签键               |
| loss_fn     | 该输出使用的损失模块           |
| loss_weight | 该输出相对于其他输出的整体权重 |
| metrics     | 该输出的评估指标               |

执行过程：

```text
按 name 取预测
    → 按 target 取标签
    → 计算未加权 loss
    → 更新当前阶段的 Metric
    → 返回 loss 和 Metric 对象
```

Objective 不直接记录 Lightning 日志，也不执行 optimizer.step。

它继承 nn.Module，使内部 loss 和 Metric 能作为子模块注册和迁移设备。不要简单替换成未注册的普通对象容器。

### 8.4 多输出与多个损失项

需要区分：

- 不同预测输出：分别配置 Objective，例如两个不同标签。
- 同一预测输出的多个 loss：在该 Objective 的 loss_fn 中组合。
- 跨输出的联合监督或特殊优化算法：必要时替换 Task。

同一个输出不要因为使用多个 loss 就重复创建同名 Objective，否则会重复指标计算并产生日志键冲突。

当前支持 WeightedSumLoss：

```yaml
loss_fn:
  _target_: soh_pylut.tasks.losses.WeightedSumLoss
  terms:
    - weight: 1.0
      loss_fn:
        _target_: torch.nn.MSELoss
        reduction: mean

    - weight: 0.1
      loss_fn:
        _target_: torch.nn.L1Loss
        reduction: mean
```

对于输出 o：

$$
L_o=\sum_j a_{oj}\ell_{oj}(\hat{y}_o,y_o)
$$

Task 汇总：

$$
L_{\mathrm{total}}=\sum_o w_oL_o
$$

其中：

- terms 中的 weight 是组合损失内部权重。
- Objective 的 loss_weight 是输出级整体权重。
- metrics 仍按输出配置一份，不随损失项重复。

当前组合损失只返回汇总标量，不单独记录各内部损失项。使用组合损失后，阶段总 loss 不再等同于某个单独的 MSE 或 MAE。

### 8.5 Metric 状态管理

Metric 是有状态对象。当前 Objective 为 train、val、test 分别克隆独立实例，避免统计状态混用。

指标更新使用：

```python
metric.update(prediction.detach(), target.detach())
```

detach 仅用于指标路径，不影响 loss 的反向传播。

Objective 返回 Metric 对象，而不是每批计算出的数值；Task 将对象交给 self.log / self.log_dict，由 Lightning 按 epoch 聚合和管理重置。

不能把每批 RMSE 简单平均，作为整个 epoch 的 RMSE。

Objective.forward 会更新指标状态，因此同一批数据不应仅为查看结果而重复调用。

### 8.6 日志 batch_size

当前日志配置为 epoch 级记录：

```python
on_step=False
on_epoch=True
batch_size=实际样本数
sync_dist=True
```

对于 batch 均值形式的 Tensor loss，epoch 聚合为：

$$
L_{\mathrm{epoch}}=\frac{\sum_i B_iL_i}{\sum_i B_i}
$$

batch_size 在这里是日志聚合权重，不是设置 DataLoader 批大小，也不改变反向传播。

例如，81 个样本按 32 组批，实际批大小为 32、32、17。最后一批不能仍按 32 加权。

TorchMetrics 对象根据自身累计状态计算结果，不依赖该参数平均每批指标。

当前日志名称包括：

| 日志                              | 含义                       |
| --------------------------------- | -------------------------- |
| train_loss / val_loss / test_loss | 各阶段的加权总损失         |
| val/y/loss                        | y 输出未乘输出级权重的损失 |
| val/y/mae / val/y/rmse            | y 输出的验证指标           |

更改日志名称时，需要同步检查 Callback、结果消费方和相关测试。

### 8.7 优化器和学习率调度器

Hydra 将 `_partial_: true` 的 optimizer 创建为工厂，Task 在 configure_optimizers 中绑定：

```python
optimizer = optimizer_factory(params=self.parameters())
```

scheduler 随后绑定 optimizer。

必须区分：

- scheduler 构造参数，例如 step_size、gamma。
- Lightning 调用策略，例如 interval、frequency、monitor。

调用策略不能作为参数传给 PyTorch scheduler 构造函数。采用当前自动优化 Task 时，不要再在训练步骤中手动调用 scheduler.step。

## 9. Tracking 与本地产物

### 9.1 Tracking 开关

`tracking.enabled: false` 表示关闭外部 tracking，Trainer 获得 `logger=False`。

它不表示关闭所有训练信息：

- Callback 仍可监控指标。
- checkpoint 和本地结果仍可保存。
- 终端进度、警告不受此开关统一控制。

启用 tracking 后，当前实现创建 MLFlowLogger，并将它注入 Trainer。Task 使用 Lightning 的日志接口，不直接调用 MLflow API。

自动转发的是通过 Logger 机制记录的内容，不是所有终端输出、Python 日志或整个配置目录。

### 9.2 TrackingSession

组件构建、fit、test 和结果保存位于 tracking 作用域内。

训练结束后：

- `log_summary()` 记录 summary 命名空间中的最终指标。
- `log_artifacts()` 上传本地 `train_result.yaml`。
- checkpoint 上传由 MLFlowLogger 根据 log_checkpoints 控制。
- 会话正常结束后才返回成功结果；异常继续向调用方传播。

当前代码没有自动上传整个运行目录、源码或所有配置文件。

`tracking.log_checkpoints` 直接透传给 MLFlowLogger 的 `log_model`，只控制已生成 checkpoint 的上传，不控制本地保存：

| 值 | 上传行为 |
| --- | --- |
| `false` | 不上传 checkpoint，启用 tracking 时仍可记录指标与 `train_result.yaml` |
| `true` | 通常在 Logger 收尾时上传保留的 checkpoint；`save_top_k=-1` 时会在训练中上传 |
| `"all"` | 在 checkpoint 保存事件中扫描并上传新增或更新的 checkpoint |

默认 checkpoint 配置使用 `save_top_k=1`，因此 `log_checkpoints=true` 不表示每个 epoch 都实时上传，也不表示保留全部 epoch 的 checkpoint。
实际生成哪些文件仍由 ModelCheckpoint 的保存频率、`save_top_k` 和 `save_last` 决定。

异常收尾时，当前 tracking 将 `KeyboardInterrupt`、`SystemExit` 和 `InterruptedError` 归为 `KILLED`，其他异常按 `failed` 收尾。
其中没有单独识别 Optuna 的 `TrialPruned`：启用 MLflow 时，相应 Run 按失败状态结束，但 Optuna 中仍记录为 `PRUNED`，不会因此改变异常传播及后续搜索行为。
因此 tracking Run 的结束状态不能直接代替 HPO trial 状态，详见 [HPO 模块文档](run_hpo.md) 第 6.2 节。

### 9.3 保存位置

默认本地运行产物：

```text
runs/<实验名>/<运行名>/
├── checkpoints/
│   ├── best.ckpt
│   └── last.ckpt
└── train_result.yaml
```

实际 checkpoint 文件名和保存行为由 Callback 配置决定。

使用当前 SQLite tracking 配置时，MLflow 数据另外存储：

- `mlflow.db`：实验、run 和指标等元数据。
- `mlartifacts/`：上传的文件产物。

本地 checkpoint 由 Lightning Callback 保存，本地结果 YAML 由项目保存。上传到 MLflow 的文件是另外的产物副本，不是共同写入同一文件。

`train.log`、验证报告等文件不是当前 runner 自动生成的标准产物；如需要，应显式配置或由验证工具生成。

## 10. 结果语义与异常处理

`collect_training_result()` 返回 TrainResult，即普通的可序列化字典，不是列表。

主要字段：

| 字段                              | 含义                             |
| --------------------------------- | -------------------------------- |
| status                            | 正常完成时为 success             |
| run_dir                           | 此次运行目录                     |
| metrics.fit                       | fit 结束、test 开始前的指标快照  |
| metrics.test                      | 各测试 DataLoader 的指标字典列表 |
| selection                         | 主选择指标、方向和最佳分数       |
| best_checkpoint / last_checkpoint | 主 Callback 给出的路径           |
| mlflow_run_id                     | tracking 关闭时为 None           |

必须区分：

1. fit 结束时可见的指标。
2. best checkpoint 对应的主选择分数。
3. 加载 best checkpoint 后得到的测试指标。

fit 快照不等于 best checkpoint 对应的全部指标。

当前只接受能够转为 float 的标量指标，不会自动对向量指标取平均。

异常处理原则：

- 不吞掉组件构建、训练、测试或 tracking 异常。
- 不将中断转换成成功结果。
- 不生成零分或空结果冒充成功。
- 本地结果文件可能已在 tracking 上传失败前写入，因此文件存在不等于整个调用成功。
- 验收应结合函数正常返回或 CLI 退出码、运行日志及完整产物判断。

## 11. 新任务开发流程

### 11.1 先定义组件契约

在编码前明确：

- 数据版本、划分和训练统计量。
- 单样本与 batch 的结构、键名、dtype 和 shape。
- 模型输入及预测结构。
- 每项输出对应的标签、loss、权重和 metrics。
- 模型选择指标及方向。
- 是否执行 post-fit test。
- 本地结果和 tracking 需求。

不要通过在 runner 中硬编码任务参数弥补契约不明确的问题。

### 11.2 选择最小扩展位置

| 新需求                | 首选位置                       |
| --------------------- | ------------------------------ |
| 新数据来源或存储格式  | Adapter / Reader / Dataset     |
| 新样本预处理          | Transform 及有序配置列表       |
| 变长或图数据组批      | Collator                       |
| 新网络结构            | Model 或模型 Adapter           |
| 同一输出组合多个 loss | WeightedSumLoss 或其他损失模块 |
| 新输出监督与评估      | Objective 配置                 |
| 特殊训练或优化算法    | 新 Task                        |
| 新训练事件            | Callback                       |
| 新任务方案            | configs/training/ 下的具名配置 |

优先复用已有组件，不为普通任务复制训练流程或预先增加通用框架。

### 11.3 新建具名训练配置

具名方案继承公共 train 配置，再覆盖组件选择。现有 synthetic 配方示例：

```yaml
# @package _global_

defaults:
  - /train
  - override /data: synthetic
  - override /model: mlp_medium
  - override /task: regression
  - override /runtime: cpu
  - override /tracking: "off"
  - override /trainer: default
  - override /callbacks:
      - checkpoint
      - early_stopping
  - _self_

run:
  experiment: synthetic_mlp
```

开发新任务时新建具名方案并选择相应组件，不反复改写公共默认值。

### 11.4 分层验证

建议按以下顺序推进：

1. 构建或确认已有数据版本。
2. 检查一个样本及一个 batch 的字段、shape 和 dtype。
3. 检查模型输出与标签是否对齐。
4. 验证 loss 为标量，训练参数能获得梯度。
5. 验证 Metric 跨 batch 累计、阶段隔离及重置。
6. 关闭 tracking，完成小规模 fit、best checkpoint test 和结果保存。
7. 若任务需要，再分别验证 tracking、GPU、并行及续训。
8. 更新对应模块文档及索引。

普通 supervised 数据处理可以使用无梯度预测检查；如果任务需要通过自动微分构造力、导数或物理残差，应另外设计验证及测试阶段的梯度需求。

### 11.5 命令示例

在仓库根目录执行：

```bash
uv run dlbuild-data dataset_build=synthetic dataset_build.overwrite=false
uv run dltrain --config-name training/synthetic_mlp
```

数据已存在时，不需要重复构建。上述 overwrite=false 会避免覆盖已有版本。

配置组合检查：

```bash
uv run dltrain --config-name training/synthetic_mlp --validate-only
```

当前 validate-only 不实例化组件、不执行训练，不能替代端到端验收。

## 12. 开发与验收注意事项

- 使用 `lightning.pytorch`，不混用 `pytorch_lightning`。
- Dataset、Model、Objective 的键名和形状必须一致，特别注意 `[B]` 与 `[B, 1]` 的广播。
- 当前训练模板要求指标为可序列化的标量，不自动解释任意自定义输出。
- 静态类型检查无法从 ModuleList 推断具体子类时，可使用 cast 明确类型，不应为消除提示改用未注册的普通列表。
- 当前 transform 在三个划分间共享；训练专用增强需要额外区分。
- 当前 loss 日志按共同 batch 首维聚合；异构输出或特殊归一化需要专门设计。
- 配置唯一 ModelCheckpoint 不等于支持任意多个 checkpoint 角色。
- sync_dist 配置不代表多 GPU、分布式和多进程产物管理已经完成验收。
- 修改 loss 或 transform 后必须重新验证，不能复用旧配置的训练数值作为新配置的验收结论。
- HPO 调用方应关闭搜索期间的 post-fit test；runner 不会根据调用方身份自动关闭它。
- 上层 HPO、实验编排及独立预测命令是否可用，应以对应实现和文档为准。
- 代码、配置和文档发生冲突时，以当前源码行为为依据，并同步修正文档。

验收按实际启用的能力分层进行：

| 适用范围                          | 验收要求                                                                       |
| --------------------------------- | ------------------------------------------------------------------------------ |
| 基础训练                          | 配置可组合、组件可构建、训练正常完成、指标有效、结果文件可读取，且调用正常返回 |
| 启用 checkpoint 保存              | 保存行为符合 Callback 配置，生成的 checkpoint 可以加载                         |
| `execution.post_fit_test: true` | 测试明确加载主选择 Callback 的 best checkpoint，测试指标有效并写入结果         |
| `tracking.enabled: true`        | 外部指标、摘要及配置要求上传的产物可读取，tracking 作用域正常结束              |

`post_fit_test: false` 时，`metrics.test` 为空列表是预期行为，不能因此判定训练失败。
未启用 checkpoint 保存时，基础训练验收不要求生成 checkpoint；但启用 post-fit test 仍必须有可用的主选择 best checkpoint。
tracking 关闭时，`mlflow_run_id` 为 None 是预期行为。GPU、分布式或续训场景需要另外验证，不由上述基础验收自动覆盖。
