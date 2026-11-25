# configuration：配置体系与深度学习开发参考

## 1. 文档目标

本项目使用 Hydra、OmegaConf 和 YAML 组织配置，通过组件选择、配置组合和参数覆盖支持不同深度学习任务。

本文用于指导 Agent 判断配置归属、开发可替换组件，以及复用统一训练流程。

当前已包含 DataModule、Model、Task、组件构建和 tracking 实现。下文区分已有消费接口与新组件应遵循的约定；实现存在不表示任意配置组合均已验证。当前支持范围与限制集中记录在第 8 节。
训练执行流程、组件契约及验收要求见 [run_train 模块文档](run_train.md)，本文侧重配置归属与组合方式。

基本原则：

- 单次训练、实验训练 job 和训练 HPO trial 共享 `run_train`。
- 数据、模型和训练算法的差异通过组件及配置表达。
- 公共 runner 不解释具体 batch、模型输出、loss 或 metric。
- 配置声明不代表功能已经实现，实际支持范围以消费代码和验证结果为准。
- 统一使用 `lightning.pytorch`，不混用 `pytorch_lightning`。

## 2. 主配置与执行关系

`configs/` 下的主要配置入口：

| 主配置                 | 注册命令 / 入口     | 职责                             |
| ---------------------- | ------------------- | -------------------------------- |
| `build_dataset.yaml` | `dlbuild-data`    | 构建并保存数据版本、划分和统计量 |
| `train.yaml`         | `dltrain`         | 组合组件并执行一次训练           |
| `compress.yaml`      | `run_compress` / `dlrun` 的 `compress` job | 只配置一个无训练转换；评价由压缩 workflow 负责 |
| `postcalibrate.yaml` | 后校准 workflow / Python（阶段入口暂不可运行） | 组合校准方法、标签预算、级联及完整评价 |
| `experiment.yaml`    | `dlrun`           | 定义有序训练、HPO 与压缩任务清单 |
| `matrix.yaml`        | `dlmatrix`        | 定义通用参数矩阵（`items × grids`）与目标任务入口 |
| `hpo.yaml`           | `dlhpo`           | 定义超参数搜索方案               |

注册命令不代表对应执行链路已经可用，当前限制见第 8 节。

`train.yaml` 是训练配置的基础。实验编排按 job 类型选择操作，HPO 按 study 类型分发 trial：

```text
单次训练 → run_train
HPO → run_hpo → 任务配方 + trial 参数覆盖 → run_train / run_compress
实验编排 → train job → 训练配方 + job overrides → run_train
         → hpo job → HPO 方案 + job overrides → run_hpo
         → compress job → 单次压缩配方 + job overrides → run_compress
```

实验编排和 HPO 不应直接把自身配置当作训练配置，也不应复制训练循环。

数据构建是独立流程。训练读取已保存的数据划分与统计量，不在训练期间重新划分数据或拟合标准化统计量。

### 2.1 默认主配置与具名任务配置

`configs/` 根目录下的主配置是可继承、可覆盖的默认配置，主要定义默认组件组合及执行所需的基础字段，不用于反复记录具体任务的差异。

新增任务或实验方案时，应创建独立的具名配置：

| 任务类型   | 默认主配置                     | 新任务配置位置                          |
| ---------- | ------------------------------ | --------------------------------------- |
| 数据构建   | `configs/build_dataset.yaml` | `configs/dataset_build/<任务名>.yaml` |
| 单次训练   | `configs/train.yaml`         | `configs/training/<任务名>.yaml`      |
| 模型压缩   | `configs/compress.yaml`      | `configs/compression/<方案名>.yaml`   |
| 后校准阶段 | `configs/postcalibrate.yaml` | `configs/postcalibration/<方案名>.yaml` |
| 实验编排   | `configs/experiment.yaml`    | `configs/experiment/<方案名>.yaml`    |
| 矩阵执行   | `configs/matrix.yaml`        | `configs/matrix/<方案名>.yaml`        |
| 超参数搜索 | `configs/hpo.yaml`           | `configs/hpo/<方案名>.yaml`           |
| 跨阶段编排 | 无统一主配置；由 workflow 引用各阶段方案 | `configs/workflow/<工作流名>.yaml` |

开发要求：

- 具名操作方案通过 `defaults` 继承对应的默认主配置，仅声明当前任务需要的组件选择和参数覆盖，不复制整份默认配置。
- 任务专属的数据、模型、超参数和实验设置写入具名配置，不直接改写公共默认值。命令行覆盖可用于临时探索，需要长期复用的方案应保存为具名配置。
- 只有公共接口、共享默认策略或基础能力发生变化时，才修改根级主配置。
- 具名方案作为 Hydra 主配置使用时，通过 `--config-name` 显式选择；需要在根节点组合和覆盖字段时，声明 `# @package _global_`。
- 将 `# @package _global_` 放在文件首行，早于路径等普通说明注释；当前 Hydra 可能因前置普通注释而忽略该指令，造成配置多嵌套一层。
- 区分具名方案入口与组件组配置。同目录中已有的组件 YAML 不会自动成为完整任务入口，也不应统一添加 `_global_`。
- 实验编排和 HPO 的具名配置仍然描述编排方案；实验 job 引用对应操作配置，每次实际训练最终使用训练配方并调用统一的 `run_train`。

例如，现有 `configs/dataset_build/synthetic.yaml` 和 `XJTU.yaml` 是由根级主配置选中的配置组成员，
分别通过 `dataset_build=synthetic` 和 `dataset_build=XJTU` 使用，不能直接当作完整主配置。
新增的完整数据构建方案可以放在同一目录，但应显式继承 `/build_dataset`，
并在根级 `dataset_build` 节点下覆盖任务参数。

### 2.2 Workflow 配置

跨阶段配置采用 `workflow` 元数据加顶层具名阶段的写法。`workflow` 放运行名称及工作流
自己消费的路径等设置；实际操作参数继续由 `experiment/`、`hpo/`、`training/` 等方案持有。
阶段若需加载独立方案，用 `config_name` 引用具名配置、用 `overrides` 覆盖该层配置。
仅供阶段直接消费的参数留在对应阶段，例如 Baseline 的 `summary.split`。

`overrides` 不会自动向下传递。例如 Baseline 的 `search.overrides` 作用于搜索实验清单，
HPO job 的预算应在该清单的 job 或 HPO 配方里调整。阶段顺序、运行时参数传递及快照由
各 workflow 入口负责，不存在通用 workflow runner。已接入的示例见
[正式基线实验](../Component_Description/baseline_experiment.md)和
[模型压缩](../Component_Description/model_compression.md)。压缩 workflow 的
`compress.task_config` 指向一次转换；`compress.grid` 和顶层 `evaluation`
只由阶段脚本消费，不交给 `run_compress`。同样的 YAML 写法不代表其他入口已接入。

## 3. 默认训练配置

```yaml
defaults:
  - data: synthetic
  - model: mlp_medium
  - task: regression
  - trainer: default
  - callbacks:
      - checkpoint
  - runtime: cpu
  - tracking: "off"
  - _self_

run:
  work_dir: .
  path: ${run.work_dir}/runs
  experiment: default
  seed: 42
  ckpt_path: null

execution:
  post_fit_test: true
```

`defaults` 用于选择配置组成员，组合后的结果位于对应命名空间中，例如 `cfg["data"]`、`cfg["task"]`。

`_self_` 明确当前文件内容的合并位置。将它放在末尾，表示当前文件的字段在前述 defaults 之后应用。

## 4. 各配置组的职责

### 4.1 `data/`：数据读取与 DataModule

对应 Lightning 的 `LightningDataModule`，负责数据读取、Dataset 创建及各阶段 DataLoader 的组织。

当前模板约定的主要字段：

| 字段             | 含义                                      |
| ---------------- | ----------------------------------------- |
| `_target_`     | DataModule 的实现路径                     |
| `dataset_root` | 已构建的数据版本位置                      |
| `dataset`      | 等待注入 split 数据和 transform 的 Dataset 工厂 |
| `transform`    | 等待注入 statistics 的样本变换工厂，或 null |
| `collate`      | 已实例化的可调用批处理器，或 null          |
| `dataloader`   | batch size、shuffle、drop_last 等加载参数 |

这些字段是本模板的接口约定，不是 Lightning 对所有 DataModule 的强制要求。

可选组件使用 YAML 的 `null` 表示空值：

```yaml
transform: null
collate: null
```

当前 TemplateDataModule 和 SyntheticDataset 已实现以下空值语义：

- `transform: null`：跳过该变换，不自动改用其他预处理。
- `collate: null`：在样本结构支持自动批处理的前提下，使用 PyTorch DataLoader 的默认 collate 行为。
- 换用其他 DataModule/Dataset 时，需要确认它们支持这些空值，不能仅根据 Lightning 类型推断业务行为。

不要使用字符串 `none` 代替 `null`。

#### 有序的样本变换流水线

当前 `configs/data/synthetic.yaml` 使用工厂构建 Compose，变换种类及执行顺序由列表决定：

```yaml
transform:
  _target_: soh_pylut.data.transforms.build_feature_transforms
  _partial_: true
  _recursive_: false

  transforms:
    - _target_: soh_pylut.data.transforms.StandardizeFeatures
      use_statistics: true
```

- 根级 `_partial_: true` 保留工厂，等待 DataModule.setup 提供已保存的 statistics。
- `_recursive_: false` 暂不实例化子变换，避免依赖统计量的组件被提前构建。
- `transforms` 的顺序就是执行顺序；增删或重排条目会改变流水线。
- `use_statistics: true` 由工厂消费并移除，用于向该变换注入 statistics，不传入变换构造函数。
- 可调用类通常直接实例化；函数型变换若需保留 sample 参数，可在该条目使用 `_partial_: true` 绑定其他参数。

流水线在 setup 时构建，Dataset 取样时调用其 `__call__()`，不在每次取样时重新构建。
当前三个划分共用同一个变换实例；训练专用随机增强需要另外区分训练与评估流水线。

设备相关的数据加载资源由 `runtime` 拥有，`data` 通过插值引用：

```yaml
dataloader:
  num_workers: ${runtime.dataloader.num_workers}
  pin_memory: ${runtime.dataloader.pin_memory}
```

`num_workers` 表示数据加载工作进程数，不是线程数。

DataModule 的训练生命周期由 Lightning 驱动，runner 不重复管理 `prepare_data()`、`setup()` 等调用。

### 4.2 `model/`：模型结构与预测接口

负责自定义模型的构造参数，包括网络结构、输入字段、输出字段等。

一般通过 `_target_` 指向 `torch.nn.Module` 实现，由 builder 创建模型实例，而不是仅返回模型类。

具体字段由模型构造函数定义。公共 runner 不要求所有模型具有相同的层数、输入维度或输出数量。

模型或按需增加的 Adapter，必须满足 Task 约定的输入输出接口。

模型负责预测，不负责：

- optimizer 和 scheduler；
- 训练循环；
- tracking 会话；
- 运行目录和结果保存。

### 4.3 `task/`：LightningModule 与监督目标

对应 Lightning 的 `LightningModule`，负责连接模型、监督目标和优化过程。

主要包括三部分：

1. `optimizer`：优化器组件。
2. `lr_schedule`：学习率调度组件及调用策略。
3. `outputs`：模型输出的监督与评估定义。

`training_step()`、`validation_step()`、`test_step()` 和 `configure_optimizers()` 的行为由 Task 代码实现，YAML 不代替这些方法。

#### 优化器

优化器需要可训练参数，因此可以通过 `_partial_: true` 先构造工厂，再由 Task 绑定参数：

```yaml
_target_: torch.optim.Adam
_partial_: true

lr: 0.01
weight_decay: 0.0
```

优化参数统一归属 `task.optimizer`，不在其他配置组重复定义。

#### 学习率调度器

区分调度器构造参数和 Lightning 调用策略：

```yaml
scheduler:
  _target_: torch.optim.lr_scheduler.StepLR
  _partial_: true
  step_size: 10
  gamma: 0.1

interval: epoch
frequency: 1
```

其中：

- `scheduler` 描述如何创建 PyTorch 调度器。
- `interval`、`frequency` 描述 Lightning 何时调用它。
- 使用 `ReduceLROnPlateau` 等指标驱动调度器时，还需要配置 `monitor`。
- 调用策略不能作为参数传入 PyTorch 调度器构造函数。

当前 SupervisedTask 在获得 optimizer 后创建 scheduler，并将调用策略放入 Lightning 的优化配置，而不是传入 scheduler 构造函数。
`lr_schedule: null` 表示不使用调度器；新 Task 应明确实现相应消费逻辑。

#### 输出监督与评估

```yaml
outputs:
  - _target_: soh_pylut.tasks.objectives.OutputObjective
    name: y
    target: y
    loss_weight: 1.0

    loss_fn:
      _target_: torch.nn.MSELoss

    metrics:
      mae:
        _target_: torchmetrics.regression.MeanAbsoluteError
```

字段含义：

| 字段            | 含义                                   |
| --------------- | -------------------------------------- |
| `name`        | 模型预测结果中的键                     |
| `target`      | batch 中真实标签的键，不是标签数据本身 |
| `loss_weight` | 当前输出损失的权重                     |
| `loss_fn`     | 当前输出使用的损失函数                 |
| `metrics`     | 当前输出需要记录的评估指标             |

`outputs` 定义“如何监督和评估模型输出”，不直接规定 `forward()` 或 `training_step()` 的返回结构。

典型关系为：

```text
模型预测
  → 按 name 选取预测值
  → 按 target 选取标签
  → 计算各输出的加权 loss 和 metrics
  → Task 返回训练步骤所需结果
```

多输出任务可以为不同输出配置不同 loss、权重和 metrics。未声明的模型输出不会因此自动被删除。

train、val、test 使用的有状态 Metric 应相互独立，避免累计状态混用。

#### 同一输出的多个损失项

一个 OutputObjective 对应一个被监督的输出，不是一个任意的损失项。
上例是单损失用法；当前 `configs/task/regression.yaml` 将同一输出的 MSE 和 L1 组合在 loss_fn 中：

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

- `terms[].weight` 是组合损失内部各项的权重，`loss_weight` 是整个输出的权重。
- metrics 仍与 loss_fn 并列，按输出配置和更新一份，不随损失项重复。
- 不要为同一输出的多个损失创建同名 Objective，否则会产生重复指标及日志键冲突。
- 当前 WeightedSumLoss 只返回加权和，不单独记录各内部损失项。
- 使用组合损失后，`train_loss`、`val_loss`、`test_loss` 表示加权总损失，不再等同于单独的 MSE。

通用 Task 模板应与具体监督方案区分：通用模板描述组件接口，具体输出键、loss 和权重可由任务预设或 `training/` 配方提供。不要求为每个任务复制 Task 类。

### 4.4 `trainer/`：Trainer 执行参数

对应 `lightning.pytorch.Trainer` 的执行参数，例如：

- 最大训练轮数；
- 验证频率；
- 梯度裁剪和梯度累积；
- batch 数量限制；
- 日志记录频率。

例如：

```yaml
max_epochs: 5
log_every_n_steps: 1
```

Trainer 管理训练过程，Task 定义一个 batch 如何计算和优化。

即使 callbacks 已独立配置，也应保留 `trainer/`，而不是将 Trainer 参数分散到其他配置组。

### 4.5 `callbacks/`：训练事件组件

用于配置 checkpoint、early stopping 等 Callback，采用具名映射组织：

```yaml
model_checkpoint:
  _target_: lightning.pytorch.callbacks.ModelCheckpoint
  monitor: val_loss
  filename: best
  save_last: true
```

配置中的 Callback 描述由 factory 实例化；Python 调用方还可以显式注入 Callback 实例。

两者分别通过 `callbacks_cfg`（根级具名配置映射）和 `callbacks`（运行时 Callback 实例序列）传入 factory，再统一组装到 Trainer。

在具名训练方案的 defaults 中，可以覆盖继承的 Callback 选择：

```yaml
# @package _global_

defaults:
  - /train
  - override /callbacks:
      - checkpoint
      - early_stopping
  - _self_
```

各 Callback 配置使用不同的顶层名称，组合后形成根级 callbacks 映射；不要将普通的字符串列表直接写成根级 callbacks 字段。
当前支持多个不同类型的 Callback，但配置中的 ModelCheckpoint 只能有一个，它被按类型识别为主选择 Callback。
配置名 `model_checkpoint` 没有特殊选择作用，运行时追加的 Callback 不会自动成为主选择 Callback。

Callback 的 `monitor` 必须与 Task 实际记录的指标名称一致，`mode` 必须符合该指标的优化方向。

若未显式设置 checkpoint 的 `dirpath`，由运行上下文注入当前运行目录下的 `checkpoints/`。

不要默认启用所有 Callback。例如，`LearningRateMonitor` 需要 Logger，不能忽略 `tracking=off` 的运行方式。

### 4.6 `runtime/`：设备与运行资源

负责：

- `accelerator`；
- `devices`；
- `precision`；
- DataLoader 的 `num_workers`、`pin_memory` 等资源参数。

这些参数由 runtime 统一拥有，其他组件通过引用或显式注入使用。

不能将整个 runtime 配置直接传入 Trainer，因为其中可能包含 `dataloader` 等非 Trainer 参数。

### 4.7 `tracking/`：训练记录与 MLflow

负责外部 tracking 会话、Lightning Logger 绑定以及指标和产物记录。

当前配置包含关闭记录和 MLflow 两类方案。

职责边界：

- tracking 创建和结束会话；
- tracking 为 Trainer 提供 Logger；
- Task 通过 Lightning 日志接口记录指标，不直接操作 MLflow 会话；
- tracking 关闭时，训练仍应能运行；
- 本地结果与 checkpoint 不应依赖 MLflow 才能使用。

训练实验名称由 `run.experiment` 拥有，tracking 通过引用使用，不重复维护另一份实验名称。

`enabled: false` 关闭外部 tracking，不关闭 Callback 指标、本地 checkpoint、结果保存或终端信息。
当前启用方案使用 MLFlowLogger 转发 Lightning 日志；不会自动采集全部配置参数、源码、终端输出或整个运行目录。
最终摘要由 TrackingSession 记录，`log_artifacts()` 上传 `train_result.yaml`；checkpoint 上传由 `log_checkpoints` 控制。
`tracking.log_checkpoints` 直接传给 MLFlowLogger 的 `log_model`，支持 `false`、`true` 和字符串 `"all"`。
它不控制本地 checkpoint 是否生成；上传时机及与 checkpoint 保留策略的关系见 [run_train 模块文档](run_train.md) 第 9.2 节。

当前 SQLite 方案分别使用 `mlflow.db` 和 `mlartifacts/` 保存元数据及上传产物，与 `runs/` 中的本地训练文件分开。
完整的调用及保存语义见 [run_train 模块文档](run_train.md)。

### 4.8 `run`：运行身份、路径与恢复

| 字段           | 含义                                           |
| -------------- | ---------------------------------------------- |
| `work_dir`   | 配置路径表达式的基础值，不表示自动切换工作目录 |
| `path`       | 运行输出的基础目录                             |
| `experiment` | 单次训练所属实验名称                           |
| `seed`       | 本次训练随机种子                               |
| `ckpt_path`  | 恢复训练所使用的 checkpoint 输入路径           |

`ckpt_path: null` 表示不从已有 Lightning checkpoint 恢复训练，不表示禁止保存 checkpoint。

新运行默认采用以下目录结构：

```text
runs/<experiment>/<时间戳>-<随机标识>/
├── config.yaml
├── checkpoints/
└── train_result.yaml
```

恢复训练时，当前路径契约约定 checkpoint 位于：

```text
<原运行目录>/checkpoints/<文件>.ckpt
```

并沿用原运行目录；已有 `config.yaml` 不覆盖，缺失时才补写。

路径解析由 runtime 统一负责。CLI 从仓库根目录执行，`run.path`、非空的
`run.ckpt_path` 及 `hpo.output_dir` 的相对路径均以仓库根目录为基准，而不是 `work_dir`。
具体示例见 [run_train 模块文档](run_train.md) 第 4.1 节。

### 4.9 `execution`：训练主干执行策略

当前主要字段：

```yaml
execution:
  post_fit_test: true
```

含义是在 fit 完成后，加载选中的 best checkpoint 执行测试，得到测试指标，而不是重新训练或拟合测试集。

启用它需要：

- 有可用测试数据；
- 主选择 Callback 已产生 best checkpoint；
- Task 实现测试逻辑。

不能在没有 best checkpoint 时静默退回当前内存权重。

HPO 搜索期间应关闭 post-fit test，避免使用测试集选择超参数。

## 5. 配置组合与实例化约定

需要区分三个阶段：

1. Hydra 组合配置并应用覆盖。
2. OmegaConf 解析插值并转换为普通数据。
3. builder/factory 根据 `_target_` 实例化组件。

组合成功不代表组件能够导入、构建或训练。

当前 CLI 在分发前调用 `to_plain_dict()`，向对应 runner 传入已组合、解析的操作配置。
`run_train` 接收完整训练配置，不再次解析命令行或选择训练配方；`run_hpo` 接收搜索配置，
根据 `hpo.task_config` 组合任务配方，再按 `hpo.study_type` 分发。

公共组合入口为 `utils.config.compose_config(config_dir, *, config_name, overrides=())`，返回尚未解析插值的 `DictConfig`。
CLI 用它组合操作配置；HPO 用它组合任务配方，在写入 trial 参数后才调用 `to_plain_dict()`，以保留参数引用关系。

直接从 Python 传入普通字典时，不会自动组合 defaults 或解析字典中的插值，调用方应准备完整配置。

其他约定：

- `_target_` 必须对应实际组件。
- 需要延后绑定运行时依赖时，使用 `_partial_: true`。
- `_partial_` 产生的工厂仍需由消费方调用。
- 在 Hydra 配置组合阶段，映射按字段递归合并；子配置未覆盖的父字段会保留，不能将该阶段的映射覆盖理解为整块替换。
- 列表覆盖通常替换整个列表，不按元素逐项合并。
- 一个参数只有一个拥有者，不通过重复定义制造隐式优先级。
- 不新增没有明确消费者的配置字段。

该合并规则也适用于 `hpo.search_space` 及每项参数规格：新增搜索项不会移除父搜索项，修改 `type` 不会自动清除原来的采样选项。
例如将学习率从 `float` 改为 `categorical`，若仍残留 `low`、`high`、`log`，这些字段会传给不支持它们的采样方法并导致异常。
需要更换规格时应明确清理旧字段或重置后设置完整搜索空间，示例见 [HPO 模块文档](run_hpo.md) 第 3.3 节。

## 6. 具名方案、训练配方与实验编排

四类具名方案分别继承根级默认主配置，并遵循第 2.1 节的存放规则。以下 `my_dataset`、`my_matrix`、`my_search` 均为新增配置示例，不表示仓库中已经存在这些文件。

### 6.1 数据构建方案

新增数据构建任务时，在 `configs/dataset_build/` 下创建完整方案入口，例如：

```yaml
# @package _global_
# configs/dataset_build/my_dataset.yaml

defaults:
  - /build_dataset
  - _self_

dataset_build:
  name: my_dataset
  version: my_dataset_v001
  output_root: data/processed/my_dataset_v001
  source:
    n_samples: 256
```

该方案复用默认的数据来源组件、划分和统计设置，只覆盖任务差异。新增数据版本时，应核对 `version`、`output_root` 和覆盖策略，避免误写共享默认数据版本。

创建文件后，可只检查配置组合，不构建数据：

```bash
uv run dlbuild-data --config-name=dataset_build/my_dataset --validate-only
```

现有 SOH 配置组可以直接选择，不必另建主配置：

```bash
uv run dlbuild-data dataset_build=XJTU --validate-only
```

若需要独立命名的 SOH 构建入口，应先选择 SOH 组，再覆盖版本信息，而不是向
默认 synthetic 的 `source/split/statistics` 映射混入另一种协议：

```yaml
# @package _global_
# configs/dataset_build/my_xjtu.yaml（新增入口示例，当前不存在）

defaults:
  - /build_dataset
  - override /dataset_build: XJTU
  - _self_

dataset_build:
  name: my_xjtu
  version: my_xjtu_v001
```

该入口继承 XJTU 组的来源、划分、统计摘要设置及拒绝覆盖策略，输出路径通过
`${dataset_build.version}` 引用新版本。Synthetic 的比例位于 `split.ratios`，
SOH 的比例直接位于 `split.train/val/test`，且针对电池数量；两者不通用。
SOH 读取与归一化行为见 [SOH 数据组件](../Component_Description/soh_data.md)。

### 6.2 单次训练配方

`training/` 保存具名的单次训练主配置。

需要在根配置中组合和覆盖字段时，使用：

```yaml
# @package _global_

defaults:
  - /train
  - override /model: mlp_medium
  - override /task: regression
  - _self_

run:
  experiment: synthetic_mlp
```

调用示例：

```bash
uv run dltrain --config-name=training/synthetic_mlp --validate-only
```

训练配方组合公共组件，不重复复制完整组件配置。

### 6.3 实验编排与 HPO 方案

新增训练与搜索任务清单时，在 `configs/experiment/` 下继承 `/experiment`：

```yaml
# @package _global_
# configs/experiment/my_suite.yaml

defaults:
  - /experiment
  - _self_

experiment:
  name: my_suite
  on_error: raise
  jobs:
    - name: baseline
      type: train
      config_name: training/synthetic_mlp
      overrides:
        - run.seed=42
    - name: parameter_search
      type: hpo
      config_name: hpo/synthetic_mlp
      overrides:
        - hpo.n_trials=5
```

新增搜索方案时，在 `configs/hpo/` 下继承 `/hpo`：

```yaml
# @package _global_
# configs/hpo/my_search.yaml

defaults:
  - /hpo
  - _self_

hpo:
  study_name: my_search
  study_type: train
  task_config: training/synthetic_mlp
  n_trials: 10
```

这两类方案覆盖编排参数，不另行维护训练流程。HPO 支持单目标串行搜索，具体接口见 [HPO 模块文档](run_hpo.md)；实验编排支持按顺序执行 `train`、`hpo`、`compress` job，具体接口、结果和异常策略见 [实验编排模块文档](run_experiment.md)。

`jobs[].overrides` 作用于 `config_name` 指定的操作配置。HPO job 内部任务的固定覆盖仍由 `hpo.overrides` 管理，不能把它与 job 覆盖列表混为一层。
重新声明 `jobs` 或 `hpo.overrides` 列表会替换原列表；训练搜索修改后者时须保留关闭测试的设置。
当前没有 `training_configs + matrix` 的自动展开接口，也不自动计算多 seed 统计或将 HPO 最优参数传给后续任务。

其他要求：

- 实验编排名和 study 名称不覆盖单条训练的 `run.experiment`。
- 数据构建、训练和参数采样的随机种子分别管理。
- 区分 fit 结束指标、最佳模型选择分数和测试指标。
- 重试不视为新的 seed 样本。
- 异常保留原语义，不把失败伪装成成功或零分。

## 7. Agent 开发流程

新增深度学习任务时，按以下顺序推进：

1. 明确 Dataset 样本、batch、模型预测和监督目标接口。
2. 检查现有组件能否复用，只实现确有差异的部分。
3. 在正确配置组中新增或复用组件配置。
4. 按任务类型在对应目录新增具名方案，继承默认主配置并组合组件；不为具体任务改写公共默认值，也不在公共 runner 中添加任务专属分支。
5. 核对配置字段与构造函数、builder、factory 的消费关系。
6. 验证配置组合、组件实例化及最小训练。
7. 按需验证 checkpoint、恢复训练和 best checkpoint 测试。
8. 同步公开接口、配置和使用方式对应的模块文档。

配置组合检查可以使用：

```bash
uv run dltrain --validate-only
uv run dltrain --config-name=training/synthetic_mlp --validate-only
```

`--validate-only` 当前仅组合并输出配置，不实例化组件，也不证明训练链路可用。

开发过程中：

- 不在公共 runner 中硬编码具体输入键、模型类型、输出数量、loss 或训练规模。
- 不为普通任务复制训练主干。
- 特殊训练过程通过替换 Task 实现。
- 新训练事件优先使用 Callback。
- 不在配置中保存凭据、运行结果或开发历史。
- 不因配置存在或检查通过，就宣称功能已经实现。

## 8. 源码入口与当前支持范围

主要入口：

| 路径                                           | 职责                     |
| ---------------------------------------------- | ------------------------ |
| `src/soh_pylut/cli.py`                     | 配置组合与操作分发       |
| `src/soh_pylut/runners/train.py`           | 单次训练编排             |
| `src/soh_pylut/runners/hpo.py`             | Optuna 搜索及 trial 操作分发 |
| `src/soh_pylut/runners/compress.py`        | 剪枝、LUT 与量化压缩编排 |
| `src/soh_pylut/runners/experiment.py`      | train/HPO/compress 任务清单串行编排 |
| `src/soh_pylut/experiments/results.py`     | 实验任务记录、状态计数与结果保存 |
| `src/soh_pylut/utils/config.py`            | 公共配置组合、转换及配置异常 |
| `src/soh_pylut/runners/components.py`      | 数据、模型和 Task 构建   |
| `src/soh_pylut/runners/trainer_factory.py` | Trainer 与 Callback 组装 |
| `src/soh_pylut/runners/lightning_state.py` | Lightning 状态与标量指标快照 |
| `src/soh_pylut/runtime/context.py`         | 运行上下文和路径         |
| `src/soh_pylut/runtime/results.py`         | 轻量结果结构与保存       |
| `src/soh_pylut/tracking/mlflow.py`         | tracking 会话与记录      |

### 8.1 已有配置与接口

- 数据构建已有 SyntheticAdapter、SOHAdapter，前者生成示例宽表，后者按 `source.dataset/root`
  选择四种来源之一并生成电池隔离的 pair 数组；当前 SOH 组配置包含 `XJTU.yaml` 和 `HUST.yaml`。
- components 已实现 DataModule、Model 和 Task 的 Hydra 实例化及运行时依赖注入。
- TemplateDataModule 从已有数据版本还原 Adapter 并调用 read_dataset，构建和缓存三个划分的 Dataset；不在训练时重新划分或拟合统计量。
- 数据组件已支持有序 Compose 流水线、统计量注入、`transform: null` 和 `collate: null`。
- MLPRegressor 已实现根据输入键读取 batch、按输出键返回预测字典的接口。
- SupervisedTask 已实现训练、验证、测试、分阶段 Metric 状态管理，以及 optimizer 和 scheduler 工厂的消费。
- OutputObjective 和 WeightedSumLoss 已实现输出级监督及同一输出的组合损失。
- Trainer factory 已接通 trainer、runtime、根级 callbacks 和外部 Logger，配置中的唯一 ModelCheckpoint 作为主选择 Callback；运行时追加的 Callback 不改变主选择身份。
- tracking 已实现关闭记录和 MLflow 两种路径，以及最终摘要和结果文件上传。

以上描述已有源码接口，不表示全部配置组合、设备或运行模式均已验证。
更换模型、损失或变换后，应按 [run_train 模块文档](run_train.md) 重新验收，不将旧配置的运行结果直接作为新配置的验证依据。

### 8.2 当前限制与验证边界

- SOH pair 已接入六模型训练配方。per-CSV 全轨迹归一化已应用于产物，
  不应再套用 synthetic 的 StandardizeFeatures；见 [SOH 六模型](../Component_Description/soh_models.md)。
- 当前 DataModule 一次读取三个划分并共用同一条变换流水线，没有内置训练专用随机增强或大数据懒加载策略。
- 当前 SupervisedTask 要求非空且名称唯一的 Objective、标量均值损失及共同 batch 首维；异构输出或特殊归一化需要调整组件或替换 Task。
- 指标快照只接受可转为 float 的标量，不自动对向量指标取平均。
- 当前配置不支持多个 ModelCheckpoint 的主次角色选择，组合损失也不单独输出各损失项日志。
- tracking 不自动上传完整配置、源码或整个运行目录；关闭 tracking 的训练通过不能替代 MLflow 路径的验证。
- GPU、分布式和续训需要分别验证，不能仅根据配置字段或 sync_dist 选项认定端到端行为已验收。
- HPO 已实现单目标串行训练搜索和 YAML 结果导出；当前不注入 trial 剪枝回调，不提供数据库恢复或并行 trial。压缩搜索尚无评价目标链路，详见 [HPO 模块文档](run_hpo.md)。
- 实验编排支持串行 `train`/`hpo`/`compress` job、状态快照、按 job 续跑和异常策略；没有矩阵自动展开、依赖调度或统计聚合。公共 CLI 的顶层 `--validate-only` 不加载各 job 的配置，详见 [实验编排模块文档](run_experiment.md)。

### 8.3 配置复用建议

`task/supervised.yaml` 提供通用 Task 模板和必填 outputs。
当前 `task/regression.yaml` 独立声明相同的 Task 类型及优化配置，没有通过 defaults 继承该模板。
后续可按需要统一复用，但这是配置维护优化，不是当前训练执行的前置条件或功能缺失。

接口或支持范围变化时，应同步更新本节；详细执行行为集中维护在 run_train 文档中，不将目标设计或未验证组合写成已有能力。
