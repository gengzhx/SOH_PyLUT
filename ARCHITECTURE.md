# soh_pylut 框架架构设计

## 1. 文档范围

本文描述深度学习模板框架的整体设计、公共模块职责和扩展边界。

具体深度学习项目的目标、业务流程、组件协作及关键设计决策记录在
[PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md)。
本文不负责具体项目的总体方案，也不因新增普通业务组件而同步扩写框架架构。

本文是架构说明，不是功能完成清单。
已完成模块的详细设计与使用方式通过
[模块文档索引](docs/Completed_Module.md) 查阅。

下述调用链和模块分工描述目标架构，不表示所有组件或命令已经可用。
配置声明、源码存在和端到端验证通过是不同状态；当前支持范围与限制以对应模块文档和源码为准。

尚未需要的目录和模块按实现需求创建，不预先填充空文件。

## 2. 架构目标

- 新增深度学习任务主要通过配置和可替换组件完成。
- 单次训练、训练 HPO trial 和实验训练任务共享唯一的 `run_train` 主干。
- 数据、模型、任务、运行基础设施和实验编排保持职责分离。
- 领域差异留在组件中，公共执行流程不理解具体任务的数据与算法。
- 可替换组件层（`data_build/`、`data/`、`modeling/`、`tasks/`）直接承载具体项目的业务实现，子目录仅按功能分层按需划分（如 `adapters/`、`layers/`），不按项目名在各层重复嵌套；模板示例代码（如 `synthetic`）仅作初始脚手架，派生项目接入真实业务后应直接替换或移除。
- 本地产物可独立使用，MLflow 不替代本地结果保存。

## 3. 外部工具职责

| 工具      | 职责                                        |
| --------- | ------------------------------------------- |
| Hydra     | 配置组合、参数覆盖和组件实例化              |
| Lightning | 训练循环、设备、精度、checkpoint 和训练事件 |
| Optuna    | 参数采样、trial、pruning 和搜索状态         |
| MLflow    | 参数、指标、产物及运行关系                  |

统一使用 `lightning.pytorch`。

## 4. 总体调用关系

```text
CLI / Python 调用
    ├── 数据构建配置 → 数据构建流水线
    ├── 单次训练配置 → run_train
    ├── HPO 配置 → run_hpo → trial 配置 → run_train / run_compress
    ├── 压缩配置 → run_compress（单次无训练转换）
    ├── 后校准 workflow → run_postcalibration → run_train / 可选纯压缩转换 / 冻结评价
    ├── 实验配置 → run_experiment
    │                 ├── train job    → run_train
    │                 ├── hpo job      → run_hpo
    │                 └── compress job → run_compress
    └── 矩阵配置 → run_matrix → run_experiment

run_train → DataModule / Model / Task → Trainer → 本地结果 / Tracking
```

HPO 负责生成 trial 操作配置，实验编排负责组合各 job 的配置并消费对应结果；两者均不复制训练实现。
压缩分发、搜索可用性及后校准级联的当前限制见对应模块和组件文档。

## 5. 模块职责

下表的源码路径相对于 `src/soh_pylut/`；尚未实现的模块仅表示职责边界，不要求提前创建。

| 模块                           | 负责                                                      | 不负责                               |
| ------------------------------ | --------------------------------------------------------- | ------------------------------------ |
| `cli.py`                     | 命令参数、配置组合、操作分发和终端输出                    | 具体训练逻辑                         |
| `runners/train.py`           | 单次训练流程编排                                          | batch、模型输出、loss 和 metric 语义 |
| `runners/hpo.py`             | 任务配置覆盖、Study 编排、runner 分发与 objective 提取   | 训练循环与任务专属算法               |
| `runners/compress.py`        | 单次无训练剪枝、LUT 构建、量化与最终资产保存             | 网格展开、评价、训练和微调           |
| `runners/postcalibrate.py`   | 后校准训练调度、可选级联转换、资产冻结与完整评价         | 独立训练循环与损失实现               |
| `runners/experiment.py`      | train/HPO/compress 任务清单的串行编排、配置覆盖与异常策略 | 独立训练、参数采样与任务专属算法     |
| `runners/matrix.py`          | 通用 `items × grids` 矩阵展开、调用 `run_experiment` 及产物汇总 | 任务专属逻辑与离线指标评估           |
| `runners/components.py`      | 组件实例化与依赖注入                                      | 训练循环                             |
| `runners/trainer_factory.py` | 创建 Trainer、实例化 Callback、注入外部 Logger            | 创建 Logger 或 tracking 会话         |
| `runners/lightning_state.py` | 将 Lightning 状态转换为普通数据快照                       | 结果持久化                           |
| `runtime/`                   | 上下文、路径、运行目录和轻量训练结果                      | 领域计算和实验调度                   |
| `data_build/`                | 构建并持久化数据版本                                      | 训练期间重新构建数据                 |
| `data/`                      | 数据读取、Dataset、Transform、Collator 和 DataLoader      | 模型与优化逻辑                       |
| `modeling/`                  | `nn.Module` 预测和模型 I/O 适配                         | 训练循环和目录管理                   |
| `tasks/`                     | Objective、loss、metric、优化器和训练步骤                 | HPO 与实验调度                       |
| 自定义 Callback（按需实现）    | Lightning 训练事件扩展                                    | 独立训练循环                         |
| `tracking/`                  | tracking 会话、Logger 绑定和记录                          | 模型计算                             |
| `hpo/`                       | 参数采样、pruning Callback 和 HPO 结果组装与保存          | 另一套训练主干                       |
| `experiments/`               | 实验任务记录、状态计数、矩阵展开与结果快照保存             | 任务调度、参数采样与指标统计聚合     |
| `utils/`                     | 公共配置组合、转换及其他小型通用工具                      | 上层业务编排                         |

当前 HPO 主编排位于 `runners/hpo.py`，可复用的采样、剪枝和结果处理位于 `hpo/`。
实验主编排位于 `runners/experiment.py`，结果处理位于 `experiments/results.py`。
实验编排消费统一的操作接口，任务差异留在配置和组件中。

## 6. 单次训练主干

统一接口：

```python
run_train(cfg, context=None, *, callbacks=()) -> TrainResult
```

固定执行顺序：

```text
准备 RunContext
    → 写入训练配置快照（续训保留已有快照）
    → 设置 seed
    → 打开 tracking
    → 构建 DataModule、Model、Task
    → 构建 Trainer
    → fit
    → 快照 fit 指标和 checkpoint 选择结果
    → 按配置加载 best checkpoint 执行 test
    → 汇总并保存结果
    → 记录 tracking 产物
```

设计约定：

- `cfg` 是已经完成组合与解析的训练配置。
- `context` 表达仓库位置和路径策略，不是第二份配置。
- `callbacks` 用于注入此次调用的运行时行为。
- DataModule 的训练生命周期由 Lightning 驱动。
- optimizer 和 scheduler 在 Task 中绑定。
- checkpoint 恢复通过显式 `ckpt_path` 交给 Lightning。
- runner 不自动搜索 checkpoint，也不根据结果文件自动跳过训练。
- 训练异常继续向调用方传播。

具体组件契约、执行行为及新任务开发与验收方式见
[单次训练模块文档](docs/Module_Description/run_train.md)。

## 7. 数据、模型与 Task

### 数据构建与训练读取分离

数据构建：

```text
create_dataset
    → create_splits
    → create_statistics
    → write_dataset
```

训练读取：

```text
read_dataset
    → Dataset
    → DataLoader
```

训练阶段复用已经保存的 split、statistics 和 Adapter 的预处理结果，
不重新划分数据，不重新拟合标准化统计量。
Builder 只将 train 传给 `create_statistics`，不保证 Adapter 的其他处理阶段也只使用训练数据；
变换时机、统计范围和存储格式由 Adapter 定义，并在对应组件文档中明确。
公共构建接口见 [data_build 模块文档](docs/Module_Description/data_build.md)，
SOH 的逐 CSV 离线归一化及 pair 格式见 [SOH 数据组件](docs/Component_Description/soh_data.md)。

DataModule 负责数据生命周期；
Reader、Dataset、Transform 和 Collator 负责具体数据差异。
样本变换通过配置中的有序列表组合为流水线，不在 Dataset 中固定任务专属的预处理顺序。

### 模型与 Task 分离

Model 负责预测，不负责训练循环、tracking 和目录管理。

Task 是连接预测、监督目标和优化过程的 `LightningModule`：

```text
Task
    ├── Model → 预测结果
    ├── OutputObjective → loss / metric
    └── optimizer / scheduler
```

`outputs` 描述如何监督和评估预测，不直接定义 Model 的 `forward()` 返回结构。
一个 `OutputObjective` 对应一项被监督的输出；同一输出的多个损失项可以通过
`WeightedSumLoss` 组合，评估指标仍按输出配置，不随损失项重复。
特殊训练过程通过替换 Task 实现，不进入 runner。

## 8. 配置归属

下表目录相对于 `configs/`：

| 配置位置           | 职责                              |
| ------------------ | --------------------------------- |
| `dataset_build/` | 数据构建入口与方案                |
| `training/`      | 单次训练入口与配方                |
| `hpo/`           | 参数搜索方案                      |
| `compression/`   | 压缩执行方案                      |
| `postcalibration/` | 后校准阶段执行方案                 |
| `experiment/`    | 训练、HPO 与压缩任务清单入口与方案 |
| `workflow/`      | 跨阶段串联与结果汇总的编排配置     |
| `data/`          | 数据读取、预处理和批处理          |
| `model/`         | 模型结构、资产加载与输入输出适配  |
| `task/`          | 监督目标、loss、metric 和优化组件 |
| `trainer/`       | Trainer 执行参数                  |
| `callbacks/`     | checkpoint 等训练事件组件         |
| `runtime/`       | 设备、精度和数据加载资源          |
| `tracking/`      | 日志、指标和产物记录              |

根级 `build_dataset.yaml`、`train.yaml`、`compress.yaml`、`postcalibrate.yaml`、
`experiment.yaml`、`matrix.yaml`、`hpo.yaml` 是可继承、可覆盖的默认配置。后校准阶段当前由 workflow/Python
调用，单次训练仍经 `dltrain`，不新增实验 job 类型。
新增任务分别在 `dataset_build/`、`training/`、`compression/`、`experiment/`、`hpo/`、`workflow/` 下创建具名方案，继承默认主配置并覆盖差异，不为单个任务改写共享默认值。
具名入口与组件组配置应明确区分，不能因位于同一目录就按同一种方式加载。
组合语法、示例和当前消费接口见 [配置开发参考](docs/Module_Description/configuration.md)。

- `run`、`execution` 由运行框架拥有。
- 优化配置统一归属 `task.optimizer`、`task.lr_schedule`。
- 同一设置只有一个拥有者，其他模块通过引用或注入使用。

CLI、实验编排与 HPO 复用 `utils.config.compose_config()`，但组合的配置层级不同：
CLI 组合操作配置，实验编排按 job 的 `config_name` 组合操作配置，HPO 再根据 `task_config` 组合 trial 的基础配方。
HPO 在应用 trial 参数后解析插值，向对应 runner 传入完整、已解析的配置。

## 9. 指标、模型选择与结果

必须区分：

| 内容         | 含义                                          |
| ------------ | --------------------------------------------- |
| fit 指标快照 | fit 结束时可见的训练和验证指标                |
| selection    | 主选择 Callback 的监控指标、方向和最佳分数    |
| test 指标    | 显式加载所选 best checkpoint 后得到的测试结果 |

fit 指标快照不等于 best checkpoint 对应的全部指标。

结果以普通、可序列化的数据结构返回。
`runtime/results.py` 负责 `TrainResult` 的结构、组装和保存；
`hpo/results.py` 负责 `HpoResult` 的结构、组装和保存；
`experiments/results.py` 负责 `ExperimentResult` 的结构、任务记录、状态计数和保存。
这些结果模块均消费普通数据，不直接读取 Trainer 内部状态。

训练结果所需的 Lightning 状态快照集中在 `runners/lightning_state.py`。
独立的剪枝 Callback 可以报告验证中间指标，但当前 `run_hpo` 不注入它。

## 10. HPO、实验编排与 Tracking

### HPO

```text
trial
    → 参数采样
    → 任务配置
    → 按 study_type 分发至 run_train / run_compress
    → 提取 objective
```

训练搜索期间通过 HPO 配置的 `overrides` 关闭 post-fit test，`run_train` 不根据调用方身份自动切换执行策略。
当前 HPO 不注入 pruning Callback；压缩 runner 不返回评价标量，压缩搜索尚未接通。
具体接口、结果与当前支持范围见 [HPO 模块文档](docs/Module_Description/run_hpo.md)。

### 实验编排

```text
有序 job 清单
    → 组合独立操作配置
    → run_train / run_hpo / run_compress
    → 更新任务记录
    → 汇总状态与保存结果
```

当前支持串行 `train`、`hpo`、`compress` 任务及默认停止、普通任务失败后继续两种策略。
中断与实验自身记录写入失败始终停止，任务结果保留成功、失败和待执行情况，不把失败记为零分。
Python 调用可指定实验目录按 job 续跑并启用 job 级进度条；不会恢复到单个 HPO trial。
当前不自动展开矩阵、重试、传递任务依赖或计算多 seed 统计；续跑重试不产生新的 seed 样本。
具体接口、保存边界及验收要求见 [实验编排模块文档](docs/Module_Description/run_experiment.md)。

### Tracking

tracking 模块拥有会话的创建和结束，
Lightning Logger 绑定同一个 tracking run。

Task 只使用 Lightning 的日志接口，
不直接操作 MLflow 会话。

## 11. 依赖方向与扩展位置

依赖方向：

```text
CLI → runners / data_build
run_experiment → run_train / run_hpo / run_compress
run_hpo → run_train / run_compress
run_postcalibration → run_train / 可选压缩转换（设计关系，当前未接通）
runners → runtime / tracking / 组件
Task → Model / Objective / 优化组件
DataModule → Reader / Dataset / Transform / Collator
```

箭头表示调用或使用，不要求全部为静态 import。
`runtime`、`utils` 和通用组件不反向调用 CLI 或上层编排。
公共层不依赖具体任务实现。
Task 不依赖具体业务模型类、Optuna trial 或 MLflow 会话。

| 新需求               | 首选扩展位置                    |
| -------------------- | ------------------------------- |
| 新模型               | Model、Adapter 和配置           |
| 新数据来源或格式     | Adapter、Reader、Dataset 和配置 |
| 新预处理             | Transform                       |
| 变长样本或图批处理   | Collator                        |
| 新监督目标           | Objective、Loss、Metric         |
| 特殊优化过程         | Task                            |
| 新训练事件           | Callback                        |
| 新数据构建方案       | `configs/dataset_build/`      |
| 新训练方案           | `configs/training/`           |
| 新搜索方案           | `configs/hpo/`                |
| 新训练与搜索任务编排 | `configs/experiment/`         |

普通任务扩展不修改 `run_train`。
确有新的通用执行能力时，可以升级主干，并同步相关架构、接口约定和模块文档。
