# run_experiment：实验编排与新任务开发参考

## 1. 模块定位与职责边界

`run_experiment` 按配置组织训练、HPO 与压缩任务，串行执行、记录状态并收集结果，是实验任务的统一编排入口。

```text
实验配置 experiment.jobs
    → train job    → run_train
    → hpo job      → run_hpo → 多个 trial（按 study_type 分发）
    → compress job → run_compress（单次纯转换）
                         ↓
                  ExperimentResult
```

任务按照列表顺序执行；一次 HPO 是一个 job，内部的 trial 不是独立的实验 job。
例如，一项训练和两项 HPO 对应三个 job，不论每项 HPO 执行多少个 trial。

本模块负责配置组合、任务分发、进度记录及结果汇总，不负责：

- 实现另一套训练循环或参数采样算法。
- 解释具体任务的 batch、模型输出、loss 或 metric。
- 自动构建数据、重新划分数据或拟合标准化统计量。
- 自动展开实验矩阵、计算多 seed 均值和标准差，或对不同任务统一排名。
- 自动将上游 HPO 的最优参数传给下游训练。

普通任务差异应通过配置与可替换组件表达，不在实验 runner 中增加任务专属分支。
固定参数网格可以通过现有 HPO 配置选用 Optuna `GridSampler`，但这不等同于多 seed 统计聚合。

## 2. 主要源码与公开入口

以下路径相对于仓库根目录：

| 路径                                        | 职责                                   |
| ------------------------------------------- | -------------------------------------- |
| `src/soh_pylut/runners/experiment.py`   | 实验主编排、job 执行及异常处理         |
| `src/soh_pylut/runners/matrix.py`       | 通用矩阵执行器：展开配置、复用 `run_experiment` 与导出产物 |
| `src/soh_pylut/experiments/results.py`  | 初始任务记录、结果结构、快照组装与保存 |
| `src/soh_pylut/experiments/matrix.py`   | `items × grids` 展开、子网格并集去重与 `matrix_result.yaml` 组装 |
| `src/soh_pylut/runners/train.py`        | 执行单次训练，返回 `TrainResult`     |
| `src/soh_pylut/runners/hpo.py`          | 执行一项搜索，返回 `HpoResult`       |
| `src/soh_pylut/runners/compress.py`     | 执行一次无训练压缩，返回资产路径，不评价 |
| `src/soh_pylut/utils/config.py`         | Hydra 配置组合与普通字典转换           |
| `src/soh_pylut/cli.py`                  | 命令参数、顶层配置组合及操作分发       |
| `configs/experiment.yaml`                 | 公共默认实验配置                       |
| `configs/experiment/soh_baseline.yaml`、`soh_loss_search.yaml` | 六模型训练与两项 HPO 的独立清单 |

公开接口：

```python
run_experiment(
    cfg, context=None, *, resume_dir=None, on_job_update=None, show_progress=False
) -> ExperimentResult
```

- `cfg`：已经组合并解析的实验配置字典，包含根级 `experiment` 节点，不是训练配置。
- `context`：`RepositoryContext`，提供仓库位置；未提供时要求当前目录为仓库根目录。
- `resume_dir`：可选固定实验目录。已有 `experiment_result.yaml` 时加载其中的 job 记录，
  跳过已成功 job；没有结果文件时在该目录启动新实验。
- `on_job_update`：可选回调，接收刚执行完且已保存的 job，或续跑时跳过的成功 job。
- `show_progress`：默认关闭；开启后显示以实验名称为标题的 job 级进度条，不依赖回调。
- 返回值：可序列化的实验结果字典；`continue` 策略下允许正常返回 `status: failed`。
- 默认失败、中断或实验记录写入失败时抛出异常，不保证返回结果；已成功写入的文件可供排查。

## 3. 输入配置与覆盖关系

### 3.1 具名实验方案

新实验在 `configs/experiment/` 下创建具名方案，继承 `/experiment`，不为任务差异反复改写公共默认配置。
例如，可新建以下两项任务的方案；它是开发示例，不是现有 `synthetic_suite.yaml` 的逐字副本：

```yaml
# configs/experiment/my_suite.yaml
# @package _global_

defaults:
  - /experiment
  - _self_

experiment:
  name: my_suite
  output_dir: runs/experiments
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

主要字段：

| 字段                      | 含义与默认行为                                                                          |
| ------------------------- | --------------------------------------------------------------------------------------- |
| `experiment.name`       | 整组实验名称，用于默认记录目录及进度条，不覆盖训练的 `run.experiment` |
| `experiment.output_dir` | 实验记录基础目录，缺省为 `runs/experiments`                                           |
| `experiment.on_error`   | `raise` 表示任务失败后停止；`continue` 表示记录普通任务失败后继续；缺省为 `raise` |
| `experiment.jobs`       | 按顺序执行的任务列表                                                                    |
| `jobs[].name`           | 任务显示名称；缺省为 `job-000` 等，不作为任务记录目录名                               |
| `jobs[].type`           | `train`、`hpo` 或 `compress`，决定调用的 runner                                           |
| `jobs[].config_name`    | 对应操作的完整 Hydra 配置入口，不带 `.yaml` 后缀                                      |
| `jobs[].overrides`      | 应用于该配置入口的 Hydra 覆盖表达式；缺省为空列表                                       |

`output_dir` 和 `resume_dir` 的相对路径以仓库根目录为基准，也可以传绝对路径。
`resume_dir` 优先于默认的实验名称、时间戳目录结构。

`jobs` 是列表，具名方案重新声明它时会替换父列表，不会按任务名称自动合并。
当前不消费旧设计中的 `training_configs` 和 `matrix` 字段，也没有独立的 `matrix` 任务类型。

### 3.2 两层覆盖必须区分

`jobs[].overrides` 覆盖的是 `config_name` 指向的操作配置：

```text
train job：训练配方 → job overrides → 完整训练配置 → run_train
hpo job：  HPO 方案 → job overrides → HPO 配置 → run_hpo
             → 任务配方 + hpo.overrides + trial 参数 → 对应 runner
compress job：压缩配方 → job overrides → 单次转换配置 → run_compress
```

因此，训练 job 可以直接覆盖 `run.seed`、`trainer.max_epochs` 或选择 `model=mlp_small`。
HPO job 则用 `hpo.n_trials` 等字段修改搜索；内部训练的固定覆盖应放在 `hpo.overrides` 中。
例如，在 job 的覆盖列表中设置轻量搜索训练：

```yaml
overrides:
  - hpo.n_trials=2
  - 'hpo.overrides=["execution.post_fit_test=false","trainer.max_epochs=1"]'
```

重写 `hpo.overrides` 会替换原列表；训练搜索必须保留关闭测试的设置及其他必要覆盖。
实验 runner 不自动修改测试策略、训练 seed 或采样 seed。
`hpo.sampler.seed` 控制参数采样，`run.seed` 控制训练随机状态，二者不能混为一谈。

每个 job 独立调用 `compose_config()`，再使用 `to_plain_dict()` 解析插值并生成普通字典。
HPO 内部仍按自身流程保留任务配置插值，待采样参数覆盖后再解析，详见 [HPO 模块文档](run_hpo.md)。
自定义 `compress` job 可选择 `compression/soh_pikan` 并显式覆盖 `source.checkpoint`。
仓库的 `experiment/soh_compression` 不是这个例子：它声明了一个尚缺 HPO 配方的 `hpo` job。
M/R/B 网格、统一评价和续跑应使用[压缩工作流](../Component_Description/model_compression.md)。

## 4. 主编排与状态保存

主函数可以分为三个阶段。

### 4.1 准备目录、配置与初始记录

1. 取得 `RepositoryContext`，读取实验设置。
2. 若未指定 `resume_dir`，按基础目录、实验名称、时间戳与随机标识创建独立目录；否则使用指定目录。
3. `create_job_records()` 一次性为全部 job 创建初始记录，状态为 `pending`，结果和错误为 `None`。
4. `collect_experiment_result()` 组装初始实验状态，状态为 `running`。
5. 保存顶层实验配置，并调用 `_save_progress()` 写入初始进度。

初始任务记录只是待执行条目的元数据，不是已经生成的训练结果，也不代表子任务配置已经加载。
如果指定目录已有结果文件，则不重新初始化 job 或覆盖原 `experiment_config.yaml`：
从结果文件恢复原 job 清单及其覆盖参数，将整体状态改回 `running`。
尚未成功的 job 执行时仍会组合当前文件系统中的具名配方；续跑不是变更清单或配方的入口。

### 4.2 遍历执行 job

```python
for job in state["jobs"]:
    if job["status"] == "success":
        continue  # 续跑时跳过已成功 job
    current_job = job
    job["status"] = "running"
    job["started_at"] = now_iso()
    _save_progress(state)

    job_dir = output_dir / "jobs" / f"{job['index']:03d}"
    _run_job(job, repository, job_dir, on_error)

    _save_progress(state)
    current_job = None
```

上例省略进度条和回调。`show_progress=True` 时，总量是实验记录中的 job 数，
已成功而跳过的 job 也计入进度；单次 HPO 只算一个 job，不展示 trial 进度。

`_run_job()` 负责组合任务配置、保存 `config.yaml`，再按 `type` 调用 `run_train`、`run_hpo` 或 `run_compress`。
成功后，它把返回结果的独立副本放入 `job["result"]`，并更新状态和结束时间；普通失败交由 `_handle_job_error()` 处理。

两次 `_save_progress()` 的内容不同：

- 开始前保存 `running` 状态和开始时间。
- 正常返回后保存 `success` 或已处理的 `failed` 状态、配置路径、结果或错误以及结束时间。

`job` 是 `state["jobs"]` 中对应字典的引用，不是副本。
`_run_job()` 原地修改 `job`，也就修改了局部实验状态 `state` 内的记录；这里没有全局变量。
内存变化不会自动写入文件，因此执行结束后仍需要再次保存。

`current_job` 用于异常发生时定位当前任务。处理结束后设置为 `None`，表示当前没有正在处理的任务，不会删除已记录的数据。
外层异常处理还会检查任务是否仍为 `running`，避免把已经完成的任务重新标记为失败。

### 4.3 汇总整体状态

全部 job 正常走完循环后，只要存在 `failed` 任务，整组实验就是 `failed`；否则为 `success`。
主函数记录结束时间，保存并返回最终快照。
这里的“正常走完”允许 `continue` 策略下的任务失败，不等于所有任务都成功。

`_save_progress()` 每次调用 `collect_experiment_result()` 深拷贝任务记录、重新统计各状态数量，再调用 `save_experiment_result()` 保存。
它同时更新内存中的 `state["counts"]`，不会通过任务结果自动推导或替换调用方提供的整体状态。

## 5. 返回结果与本地产物

### 5.1 两个记录层次

`ExperimentResult` 的 `schema_version` 为 `experiment-result-v1`，包含：

| 字段                            | 内容                                                                                          |
| ------------------------------- | --------------------------------------------------------------------------------------------- |
| `name`、`output_dir`        | 实验名称和本次记录目录                                                                        |
| `status`                      | `running`、`success`、`failed` 或 `interrupted`                                       |
| `started_at`、`finished_at` | 整组实验的开始和结束时间；运行中结束时间为 `None`                                           |
| `counts`                      | `total` 以及 `pending`、`running`、`success`、`failed`、`interrupted` 的 job 数量 |
| `jobs`                        | 全部子任务记录的独立快照                                                                      |
| `error`                       | 传播到实验层的异常摘要；无整体异常时为 `None`                                               |

每条 `ExperimentJobResult` 记录任务序号、名称、类型、配置入口、overrides、状态、起止时间、配置快照路径、结果及错误。
成功的 job 中，`result` 是对应 runner 的返回值（训练、搜索或压缩结果）。
`error` 包含 `type`、`message` 和 `traceback_path`。

`continue` 下可能出现整体 `status: failed` 但整体 `error: null`：失败已在各 job 中记录，没有异常传播到实验层。
`counts` 统计的是 job，不是训练 epoch、HPO trial 或成功保存的模型数量。

### 5.2 目录与保存边界

```text
runs/experiments/<experiment.name>/<时间戳-标识>/
├── experiment_config.yaml
├── experiment_result.yaml
├── error.log                 # 异常传播到实验层时尝试保存
└── jobs/
    ├── 000/
    │   ├── config.yaml
    │   └── error.log         # 该任务发生错误时尝试保存
    └── 001/
        └── config.yaml
```

- `experiment_config.yaml` 是本次顶层实验配置快照。
- `experiment_result.yaml` 是最新进度，不是逐条追加的事件日志。
- `jobs/<序号>/config.yaml` 是调用子 runner 前的已解析操作配置；HPO job 保存的是 HPO 配置，不是每个 trial 的训练配置。
- 配置组合失败时可能没有 `config.yaml`；未启动的任务通常也没有对应目录。
- `save_experiment_result()` 通过 `write_yaml()` 原子替换结果 YAML；整个目录不是一个事务，错误日志也不采用相同的原子写入流程。

训练和模型产物仍由子 runner 保存：

- train job 的指标、checkpoint 路径和可选 MLflow Run ID 位于 `TrainResult`，模型状态在 `.ckpt` 文件中。
- hpo job 的搜索汇总、最优参数和任务配置由 `run_hpo` 保存，各 trial 仍有独立产物。
- compress job 的 `result.manifest` 指向子 runner 保存的单个资产；该 job 不输出评价表。
- 修改 `experiment.output_dir` 不会移动子 runner 产物，也不覆盖 `run.experiment` 或 `hpo.study_name`。

默认目录隔离依赖子任务自身的路径配置；重复指定同一个续训 checkpoint 或固定 checkpoint 目录，仍可能共享产物位置。
具体约束见 [单次训练模块文档](run_train.md) 和 [HPO 模块文档](run_hpo.md)。

## 6. 异常策略与循环终止

普通配置组合或子 runner 执行失败时，`_run_job()` 调用 `_handle_job_error()`：

1. `InterruptedError` 直接向外传播，交由实验层记录中断。
2. 其他异常将 job 标记为 `failed`，记录结束时间，保存错误日志及摘要。
3. `on_error == "continue"` 时正常返回；否则抛出原任务异常。

```text
任务发生普通异常 → _handle_job_error
    ├── 正常返回 → _run_job 返回 → 保存进度 → 下一 job
    └── 抛出异常 → 退出循环 → 外层 except BaseException
                              → _finish_with_error → 再次抛出
```

循环能继续的条件是没有异常向外传播，而不是仅仅没有显式写出某个 `raise`。
`_run_job()` 的 `return` 只结束当前函数，不结束调用它的外层循环。

以下情况始终停止执行，不受 `continue` 策略影响：

- `KeyboardInterrupt`、`SystemExit` 或 `InterruptedError`。
- 实验自身的配置快照、进度或错误日志写入失败。

外层捕获 `BaseException`，是为了连用户中断一起收尾，而不是吞掉所有异常。
`_finish_with_error()` 将实验标为 `failed` 或 `interrupted`，必要时更新仍为 `running` 的当前任务，保存错误和进度；随后原异常继续抛出。
记录错误时再次失败，使用 `raise error from recording_error` 保留原异常为顶层异常，并通过异常链暴露记录失败。

需要区分实验记录与子 runner 内部保存：子 runner 内部的文件保存异常属于该 job 的执行异常，可以由实验的 `continue` 策略处理；实验自身记录写入失败则必须停止。
实验策略不改变 HPO 内部的 `catch=()`：一个普通 trial 异常仍会停止该 Study，`continue` 仅允许转到下一个实验 job。
Optuna 管理各 trial 的状态；当前 HPO 不从配置注入 trial 剪枝回调。

准备仓库上下文、解析并创建实验目录、创建初始记录发生在主函数的外层 `try` 之前；这些步骤失败时直接传播，不保证存在实验错误日志。
正常运行中的任务边界保存可以减少信息丢失，但不能保证强制杀进程、断电或磁盘故障时完成收尾。
恢复须显式传入原实验目录。

## 7. Agent 开发新任务的推荐流程

### 7.1 先验证下层能力

1. 按 [数据构建文档](data_build.md) 准备数据版本、固定划分和训练集统计量。
2. 按 [单次训练文档](run_train.md) 明确数据、模型和 Task 契约，在 `configs/training/` 下完成具名训练配方并独立验证。
3. 需要搜索时，按 [HPO 文档](run_hpo.md) 在 `configs/hpo/` 下准备搜索方案，确认目标、方向、搜索空间及测试关闭策略。
4. 最后在 `configs/experiment/` 下创建任务列表，继承 `/experiment` 并引用上述配置。

不通过修改实验 runner 弥补 Dataset、模型、Task 或指标接口的问题。
长期复用的训练或搜索差异优先写入具名方案，job overrides 用于表达当前实验中清晰、有限的差异。

### 7.2 分层使用与检查

从仓库根目录使用现有方案：

```bash
uv run dlrun --validate-only
uv run dlrun --config-name=experiment/soh_baseline --validate-only
```

默认 `dlrun` 加载 `experiment.yaml`，其当前默认任务是一项 SOH MLP 训练。
`--validate-only` 只组合顶层实验配置，不调用实验 runner、不加载各 job 的配置、不检查运行路径或实例化组件。
应分别检查被引用的训练和 HPO 配置，再执行小规模的混合实验；规模通过配置控制，不硬编码到 runner。

Python 调用示例：

```python
from soh_pylut.runners.experiment import run_experiment
from soh_pylut.utils.config import compose_config, to_plain_dict

cfg = to_plain_dict(
    compose_config(
        "configs",
        config_name="experiment/soh_baseline",
    )
)
result = run_experiment(cfg, show_progress=True)
```

直接调用 runner 可以传入 `RepositoryContext`；`cli.run_experiment(cfg)` 则沿用公共 CLI 的 Python 分发接口。
如需再次运行同一实验并跳过已成功 job，可传 `resume_dir=Path(result["output_dir"])`；
如果之前执行抛出异常且还没有返回值，可从一开始指定固定目录，便于定位续跑入口。
公共 `dlrun` 命令没有续跑或 job 级进度条开关；可在 Python runner 或调用它的 workflow 中启用。
CLI 正常拿到结果时会打印 YAML，`status != "success"` 时退出码为 `1`。
因此 `continue` 不是“始终返回退出码 0”；默认失败或中断则继续传播异常。

验收应至少覆盖：

- 混合任务按列表顺序执行，HPO 结束后才执行下一 job。
- overrides 作用于正确层级，配置快照与实际任务一致，不污染源配置或后续任务。
- job 结果与独立的训练、搜索目录及 checkpoint 能够对应。
- 默认任务失败停止，后续任务仍为 `pending`；`continue` 能继续，但整体结果为 `failed`。
- 用户中断、实验记录写入失败不会被 `continue` 忽略。
- 状态计数、起止时间及错误日志与实际执行过程一致。
- 指定原实验目录续跑时，只执行未成功的 job，不把一次 HPO 拆成多个恢复单元。

## 8. 当前支持范围与限制

- 已有源码支持 `train`、`hpo`、`compress` 三种任务、顺序串行执行及 YAML 结果保存；源码存在不等于所有组合已通过验收。
- 支持显式指定目录按 job 续跑；不恢复子任务内部训练进度，不提供并行调度、自动重试、依赖图或上游结果注入。
- 当前已支持通过独立的通用矩阵入口 `run_matrix`（CLI：`dlmatrix`、默认配置 `configs/matrix.yaml`）将 `items × grids`（支持多子网格并集去重）展开为 `experiment.jobs` 并复用 `run_experiment` 执行、续跑与汇总 `matrix_result.yaml`；`run_experiment` 自身仍不负责多 seed 统计聚合、跨任务统一指标排名或额外父会话。
- HPO 执行期间实验 job 保持 `running`，不会按 trial 更新实验进度；中断时也不保证导出完整的内存 Study 或 `HpoResult`。
- `on_error` 没有独立的枚举校验；只有精确的 `continue` 允许普通任务失败后继续，其他值均按停止处理。开发时只使用文档约定的两个值。
- 当前空 `jobs` 列表会返回零任务的 `success`；它不能证明训练链路已验证。
- Baseline 的 CPU fixture 已验证 HPO/训练 job 及按 job 续跑，见
  [正式基线实验](../Component_Description/baseline_experiment.md)；这不代表任意任务组合、GPU 或分布式模式均已验证。

相关参考：

- [模板框架架构](../../ARCHITECTURE.md)
- [配置开发参考](configuration.md)
- [CLI 使用说明](cli.md)
- [单次训练开发参考](run_train.md)
- [HPO 开发参考](run_hpo.md)
