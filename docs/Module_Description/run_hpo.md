# run_hpo：超参数搜索与新任务开发参考

## 1. 模块定位与基本原理

`run_hpo` 使用 Optuna 组织单目标搜索，按 `hpo.study_type` 将每个候选分发给 `run_train`
或 `run_compress`。训练搜索继续复用唯一的训练主干；压缩分发已存在，但内置压缩搜索方案尚未接通。

基本调用关系为：

```text
HPO 配置
    → 读取任务配方
    → 为当前 trial 采样参数
    → 生成独立的任务配置
    → 对应 runner
    → 提取优化指标
    → Optuna 比较结果并指导后续采样
    → 汇总和保存最优结果
```

HPO 不维护另一套训练循环，也不理解具体任务的 batch、模型输出、loss 或 metric 计算方式。

需要注意：

- Optuna 按 trial 逐次采样；TPE 等采样器可以利用历史结果指导后续搜索。
- 参数覆盖发生在内存中的配置副本上，不修改原始任务配置文件。
- 搜索得到的是当前搜索空间、执行预算和已完成 trial 范围内的最优结果，不保证全局最优。
- 普通深度学习任务的差异通过配置和可替换组件表达，不在 HPO runner 中增加任务专属分支。
- 搜索结束后不会自动使用最优参数再次训练，也不会自动执行最终测试。

## 2. 主要源码与公开入口

以下路径相对于仓库根目录：

| 路径 | 职责 |
| --- | --- |
| `src/soh_pylut/cli.py` | 命令解析、配置组合及操作分发 |
| `src/soh_pylut/runners/hpo.py` | Study 与 trial 主编排 |
| `src/soh_pylut/hpo/search_space.py` | 根据搜索空间采样参数 |
| `src/soh_pylut/hpo/pruning.py` | 独立的 Lightning 剪枝 Callback，当前未由 HPO runner 注入 |
| `src/soh_pylut/hpo/results.py` | 搜索结果组装与本地保存 |
| `src/soh_pylut/utils/config.py` | 通用配置组合与字典转换 |
| `src/soh_pylut/runners/train.py` | 单次训练主干 |
| `src/soh_pylut/runners/compress.py` | 单次无训练转换，不返回评价指标 |
| `src/soh_pylut/tests/test_hpo.py` | HPO 回归与真实训练测试 |

公开入口：

```python
run_hpo(cfg, context=None) -> HpoResult
```

参数说明：

- `cfg`：已经组合并解析的 HPO 配置字典，包含根级 `hpo` 节点，不是训练配置。
- `context`：`RepositoryContext`，提供仓库位置及路径策略；未提供时要求当前目录为仓库根目录。
- 返回值：可序列化的搜索结果字典。

命令行入口为：

```bash
uv run dlhpo
```

默认加载 `configs/hpo.yaml`；具名搜索方案通过 `--config-name` 选择。

## 3. 输入配置

### 3.1 公共配置结构

现有公共配置示例：

```yaml
hpo:
  study_type: train
  study_name: soh_mlp_lr
  task_config: training/soh_mlp
  n_trials: 20

  objective: selection.best_score
  direction: minimize

  overrides:
    - execution.post_fit_test=false

  sampler:
    _target_: optuna.samplers.TPESampler
    seed: 42

  search_space: {}
```

主要字段：

| 字段 | 含义 |
| --- | --- |
| `study_name` | 搜索名称，不覆盖单次训练的 `run.experiment` |
| `study_type` | `train`（缺省）或 `compress`；决定调用的 runner |
| `task_config` | 完整操作配置名，例如 `training/soh_mlp`；仅当未提供有效 `task_config` 时回退到旧 `training_config` |
| `n_trials` | 最多尝试的 trial 数 |
| `objective` | runner 返回结果中可转换为 `float` 的字段点路径 |
| `direction` | 优化方向：`minimize` 或 `maximize` |
| `overrides` | 应用于任务配方的固定 Hydra 覆盖表达式 |
| `sampler` | 带 `_target_` 的 Optuna 采样器配置；缺省或 `null` 时交给 Optuna 使用默认采样器 |
| `search_space` | 参数路径到采样选项的映射 |
| `timeout` | 可选搜索时间预算，不强制中断正在执行的 trial |
| `output_dir` | 搜索产物基础目录，默认 `runs/hpo` |

`hpo.output_dir` 的相对路径以仓库根目录为基准。路径在搜索结束、保存前解析；
`--validate-only` 不进入该步骤。

采样器的 `seed` 与训练配方中的 `run.seed` 分别管理。前者控制参数采样，后者由 `run_train` 用于训练随机状态初始化。

### 3.2 新建具名搜索方案

新任务应在 `configs/hpo/` 下创建独立方案，继承公共配置，不为任务差异反复修改根级 `hpo.yaml`。

```yaml
# configs/hpo/my_task.yaml
# @package _global_

defaults:
  - /hpo
  - _self_

hpo:
  study_name: my_task_search
  task_config: training/my_task

  search_space:
    task.optimizer.lr:
      type: float
      low: 1.0e-5
      high: 1.0e-2
      log: true

    data.dataloader.train.batch_size:
      type: categorical
      choices: [16, 32, 64]
```

这里的参数路径必须与组合后的训练配置一致，并能被对应组件消费。

配置优先级为：

```text
训练配方 → 固定 overrides → trial 采样参数
```

搜索期间必须关闭 post-fit test。公共配置已包含：

```yaml
overrides:
  - execution.post_fit_test=false
```

子方案重新声明 `overrides` 列表时会替换父列表，因此必须保留该项，以及当前任务所需的其他固定覆盖。

当前代码不会再次强制覆盖测试开关，因此不要将其加入搜索空间。

### 3.3 映射继承与搜索空间重置

Hydra 组合配置时，`search_space` 及其中的参数规格都是按字段合并的映射，而不是整块替换：

- 子方案只新增搜索项时，父方案中的搜索项仍然存在。
- 子方案只修改参数的 `type` 时，父规格中的其他选项不会自动删除。
- 将某个旧选项设置为 `null` 不等于删除，它仍会作为关键字参数传给采样方法。

例如，`hpo/soh_mlp` 中的 `task.optimizer.lr` 为 `float`，具有 `low`、`high` 和 `log`。
若子方案仅将其改成 `categorical` 并增加 `choices`，旧选项仍会被传给 `suggest_categorical()`，导致不支持的关键字参数异常。

需要切换类型或取消继承的搜索项时，应清理旧规格，或先重置、再设置完整搜索空间。
下面的命令先用 `null` 重置，再设置只搜索学习率的分类空间；它只组合并输出配置，不执行训练：

```bash
uv run dlhpo --config-name=hpo/soh_mlp \
  hpo.search_space=null \
  'hpo.search_space={task.optimizer.lr:{type:categorical,choices:[0.002,0.01]}}' \
  --validate-only
```

两项覆盖必须按上述顺序一起使用，不能将 `search_space: null` 作为最终配置。
重置会移除原先的全部搜索项；需要保留的其他参数必须在新的映射中一并声明。
长期复用的方案还应明确其搜索空间继承关系，并检查最终组合结果，而不是只阅读子 YAML 中的字段。

## 4. 主编排流程

主编排分为三个阶段：

1. 选择任务 runner，组合基础任务配置并按需实例化采样器。
2. 由 Optuna 反复调用 `objective()`，执行当前 trial。
3. 汇总并保存最优结果。

### 4.1 准备基础任务配置与 Study

`compose_config()` 根据 `task_config` 加载任务配方，并应用固定 `overrides`。

此时保留未解析的 OmegaConf 插值。后续采样参数写入配置后，再解析完整配置，避免参数引用保留旧值。

基础配置只组合一次，每个 trial 使用独立副本。

随后按需通过 Hydra 的 `instantiate()` 创建采样器，并调用：

```python
study = optuna.create_study(
    study_name=...,
    direction=...,
    sampler=...,
)
```

当前实现创建内存 Study，没有接入 Optuna 数据库存储或搜索恢复。

### 4.2 单次 trial 的 objective

内部 `objective(trial)` 的执行顺序为：

1. 使用 `suggest_parameters()` 为当前 trial 采样参数。
2. 深拷贝基础任务配置，避免不同 trial 相互污染。
3. 按参数点路径覆盖配置。
4. 使用 `to_plain_dict()` 解析插值并转换为普通字典。
5. 保存独立的任务配置快照。
6. 调用选定的 `run_train` 或 `run_compress`。
7. 记录正常返回的结果。
8. 提取目标指标并转换为 `float`，返回给 Optuna。

配置快照通过以下方式记录：

```python
trial.set_user_attr("train_config", deepcopy(task_cfg))
```

这里再次深拷贝，是为了将记录的配置与传给下游 runner 的对象隔离。当前 Optuna 内存存储不会保证复制传入的属性值。

任务正常返回后记录：

```python
trial.set_user_attr("train_result", task_result)
```

如果任务提前抛出异常，这一行不会执行。属性名保留原有 `train_*` 命名。

### 4.3 驱动搜索

`study.optimize()` 管理 trial 生命周期：

```python
study.optimize(
    objective,
    n_trials=...,
    timeout=...,
    n_jobs=1,
    catch=(),
)
```

当前实现采用串行搜索：

- `n_trials` 是尝试次数上限，不是成功结果数量。
- `timeout` 不保证立即终止当前任务。
- 若下游显式抛出 `TrialPruned`，仍由 Optuna 处理；HPO runner 不主动注入剪枝回调。
- 普通异常直接传播，停止当前搜索，不转换成默认分数。

## 5. 搜索空间与参数采样

`suggest_parameters()` 遍历搜索空间，根据 `type` 调用对应方法：

| 配置类型 | Optuna 方法 |
| --- | --- |
| `float` | `trial.suggest_float()` |
| `int` | `trial.suggest_int()` |
| `categorical` | `trial.suggest_categorical()` |

除 `type` 外的选项直接传给对应方法，例如 `low`、`high`、`step`、`log` 或 `choices`。

各个 `suggest_*()` 方法返回单个采样值。`suggest_parameters()` 将这些值组织为扁平字典，例如：

```python
{
    "task.optimizer.lr": 0.002,
    "data.dataloader.train.batch_size": 32,
}
```

随后由主编排层使用 `OmegaConf.update()` 写入任务配置。

搜索空间应围绕需要优化的训练参数设计，不应将输出路径、测试开关等框架执行策略作为候选参数。当前实现不自动判断参数路径的业务语义。

## 6. 优化指标与支持边界

### 6.1 区分指标来源

训练搜索的 `hpo.objective` 指向 `TrainResult` 中的具体标量字段：

| 示例路径 | 含义 |
| --- | --- |
| `selection.best_score` | 主 checkpoint Callback 记录的最佳分数 |
| `metrics.fit.val_loss` | fit 结束时保留的验证指标快照 |

fit 指标快照不等于最佳 checkpoint 对应的全部指标，两者不能自动互相替代。

采用 `selection.best_score` 时，需要确保：

- 训练配方配置了能够产生选择结果的 checkpoint Callback。
- Callback 的 `monitor` 是 Task 实际记录的指标。
- Callback 的 `mode` 与 HPO 的 `direction` 一致。
- 指标在不同 trial 之间具有可比性。

例如，最小化验证损失通常对应：

```text
checkpoint.monitor = val_loss
checkpoint.mode    = min
hpo.direction      = minimize
```

如果搜索包含损失权重等会改变目标尺度的参数，应考虑使用定义固定的验证指标进行比较，而不是仅依靠变化后的加权总损失。

搜索期间不使用测试指标选择超参数。

### 6.2 压缩搜索与 trial 剪枝边界

- `study_type=compress` 只改变分发。当前 `run_compress` 成功结果只有
  `status`、`run_dir`、`manifest`，没有可用于优化的评价标量；HPO 也不自动读取资产并评价。
- `configs/experiment/soh_compression.yaml` 指向尚不存在的
  `hpo/soh_pikan_compression` 配方，并尝试传递 `hpo.source_checkpoint`；
  当前 HPO runner 不读取该字段。该清单不是可执行的压缩搜索入口。
  已接入的固定网格与统一评价见 [模型压缩](../Component_Description/model_compression.md)。
- `OptunaPruningCallback` 仍可独立使用，但当前 HPO runner 不消费
  `pruner` 或 `pruning_monitor`，也不向 `run_train` 注入该回调。
  YAML 中声明旧字段不代表已启用 trial 提前停止；这与 PIKAN 活动边剪枝无关。

## 7. 返回结果与本地保存

### 7.1 Optuna 属性与文件保存的区别

`trial.set_user_attr()` 将任务配置和结果交给 Study 的存储后端，**不等同于写入本地 YAML 文件**。

当前使用内存 Study，因此尚未导出的属性会随进程结束而丢失。

搜索正常结束后，`collect_hpo_result()` 获取最优 trial：

```python
best_trial = study.best_trial

best_trial.user_attrs["train_config"]
best_trial.user_attrs["train_result"]
```

它同时收集全部 trial 的编号、状态、目标值、采样参数和已完成训练的目录。

### 7.2 HPO 汇总产物

`save_hpo_result()` 使用 `write_yaml()` 保存：

| 文件 | 内容 |
| --- | --- |
| `best_params.yaml` | 最优 trial 的采样参数 |
| `best_train_config.yaml` | 最优 trial 实际使用的任务配置，文件名保留原命名 |
| `hpo_result.yaml` | 最优参数、配置、任务结果及全部 trial 的轻量摘要，字段仍为 `best_train_config`、`best_train_result` 等 |

默认结构：

```text
runs/hpo/<study_name>/<时间戳-标识>/
├── best_params.yaml
├── best_train_config.yaml
└── hpo_result.yaml
```

其他 trial 的完整配置和结果不会全部导出到上述汇总目录。

训练搜索的 `best_train_config.yaml` 保留搜索时的执行设置，不会自动转换成最终训练或测试配置。

### 7.3 单次训练产物

每个正常完成的 trial 仍由 `run_train` 保存训练结果及 checkpoint：

```text
runs/<训练实验名>/<运行标识>/
├── config.yaml
├── checkpoints/
│   ├── best.ckpt
│   └── last.ckpt
└── train_result.yaml
```

实际文件名和保留策略由 checkpoint Callback 决定。

其中：

- `train_result.yaml` 记录指标、checkpoint 路径及可选 MLflow Run ID。
- 模型及训练状态保存在 `.ckpt` 文件中，不保存在结果 YAML 中。
- HPO 汇总目录与各 trial 的训练目录相互独立。
- MLflow 是否记录及上传 checkpoint，由训练配置控制，不由 Optuna 用户属性控制。

修改 `hpo.output_dir` 不会改变各 trial 的训练目录；后者由训练配置中的 `run.path`、`run.experiment` 和续训设置决定。
默认目录隔离以不共享续训目录或显式 checkpoint `dirpath` 为前提，相关路径约束与配置风险见 [run_train 模块文档](run_train.md) 第 4.1、5.3 节。
`tracking.log_checkpoints` 的上传时机及 `false`、`true`、`"all"` 三种设置见同一文档第 9.2 节。

## 8. Agent 开发新任务的推荐流程

### 8.1 先完成单次训练

HPO 应建立在可用的单次训练配置上。

开发新任务时，先按照 [run_train 模块文档](run_train.md) 明确：

- 数据版本、固定划分及训练集统计量。
- Dataset、batch、模型输入输出和 Task 的契约。
- 优化器、调度器、验证指标及 checkpoint 选择策略。
- 运行资源与 tracking 配置。

先确认训练配方能够独立运行，不通过修改 HPO runner 弥补组件接口问题。

训练期间读取已有数据版本，不在每个 trial 中重新构建数据、划分数据或拟合统计量。

### 8.2 配置搜索方案

1. 在 `configs/training/` 下准备具名训练配方。
2. 在 `configs/hpo/` 下创建继承 `/hpo` 的具名搜索方案。
3. 明确可比较的验证目标及优化方向。
4. 指定需要搜索的参数路径、类型和范围。
5. 保留 `execution.post_fit_test=false`。
6. 根据需要配置搜索预算和采样种子。

普通任务扩展应优先修改配置或替换组件，不复制训练主干。

### 8.3 分层验收

配置组合检查：

```bash
uv run dltrain --config-name=training/my_task --validate-only
uv run dlhpo --config-name=hpo/my_task --validate-only
```

`--validate-only` 不实例化组件，也不执行训练。HPO 的该模式只组合搜索配置，不证明其引用的训练配方可以执行。

先完成小规模训练，再执行少量 trial。必要时通过训练覆盖项降低 `trainer.max_epochs`，不在公共 runner 中硬编码测试规模。

验收时至少确认：

- 采样参数确实进入当前 trial 的训练配置。
- 不同 trial 的配置和默认运行目录相互独立。
- 优化目标与对应 `TrainResult` 一致。
- 搜索期间没有执行 post-fit test。
- 最优配置、结果 YAML 和实际 checkpoint 可以对应。
- 启用 MLflow 时，单独验证运行记录及所需产物上传。

确认工程链路后，再使用正式预算搜索。最终训练、重复种子验证和测试集评估应另行组织，不默认由 `run_hpo` 完成。

## 9. 当前限制与异常语义

- 当前仅支持单目标、串行 trial，未实现数据库持久化和搜索恢复。
- 普通任务、配置或文件保存异常直接传播，不把失败记为零分。
- 没有完成的 trial 时，没有可选的最优结果，获取 `study.best_trial` 会报错。
- 缺失、为 `null` 或不能转换为标量的目标值不会自动回退到其他指标。
- 未正常返回 runner 结果的 trial 摘要中 `run_dir` 可为 `null`，即使已产生部分文件。
- 汇总文件分别原子写入，不构成整体事务；失败退出不保证存在完整 HPO 汇总产物。
- 现有 CPU 验收不能替代新任务、GPU、DDP 或远程 tracking 的独立验证。

相关参考：

- [模板框架架构](../../ARCHITECTURE.md)
- [配置开发参考](configuration.md)
- [单次训练开发参考](run_train.md)
