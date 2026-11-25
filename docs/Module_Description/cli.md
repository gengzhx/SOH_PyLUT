# CLI：命令调用、配置组合与分发

## 1. 职责

源码：`src/soh_pylut/cli.py`。

CLI 负责解析命令参数、组合配置、调用实际处理函数，以及输出结果；不实现具体的数据构建或训练逻辑。

```text
命令行
  → pyproject.toml 注册的入口
  → cli 中的入口函数
  → _run
  → 参数解析与配置组合
  → _execute
  → handler(cfg, context=context)
```

## 2. 命令入口

`pyproject.toml` 的 `[project.scripts]` 将命令绑定到 Python 函数：

```toml
[project.scripts]
dlbuild-data = "soh_pylut.cli:build_dataset"
dltrain = "soh_pylut.cli:train"
dlrun = "soh_pylut.cli:run_experiment"
dlhpo = "soh_pylut.cli:run_hpo"
dlmatrix = "soh_pylut.cli:run_matrix"
```

例如：

```bash
uv run dlbuild-data dataset_build.seed=42
```

会调用 `soh_pylut.cli.build_dataset()`，再进入 `_run("build_dataset")`。

命令注册、CLI 入口存在和业务链路可用是不同状态。当前源码状态如下：

| 命令             | 默认主配置选择     | 当前状态                                                                            |
| ---------------- | ------------------ | ----------------------------------------------------------------------------------- |
| `dlbuild-data` | `build_dataset`  | CLI、Builder 和 SOHAdapter 均有实现；SOH 协议与验证见数据组件文档 |
| `dltrain`      | `train`          | 训练编排、组件构建、数据、模型、Task 和 tracking 均有实现；具体配置组合仍需运行验证 |
| `dlrun`        | `experiment`     | 串行编排 train/HPO/compress job，具体行为与验收边界见实验模块文档 |
| `dlmatrix`     | `matrix`         | 展开 `items × grids` 矩阵并调用 `run_experiment` 执行与汇总 |
| `dlhpo`        | `hpo`            | 已接通 Optuna 训练搜索；压缩分发存在但当前没有完整的压缩搜索链路，详见 HPO 文档 |

`dlrun --validate-only` 可用于组合默认实验配置，但不加载子任务配置，也不证明实验编排能够执行。
入口或业务实现改变时，应同步更新本表，不通过文档描述掩盖代码缺口。

单次训练的执行流程、组件契约及验收要求见 [run_train 模块文档](run_train.md)。

数据构建默认选择 `HUST`。现有 SOH 的 `XJTU.yaml` 也是组配置，使用：

```bash
uv run dlbuild-data dataset_build=XJTU --validate-only
```

去掉 `--validate-only` 才执行实际构建；版本已存在且 `overwrite: false` 时会拒绝覆盖。
不要使用 `--config-name=dataset_build/XJTU` 代替组选择，
具体输入、落盘协议及训练接入限制见 [SOH 数据组件](../Component_Description/soh_data.md)。

`cli.run_hpo()` 使用内部操作名 `hpo`，与公共默认配置 `hpo.yaml` 保持一致；
`OPERATIONS["hpo"]` 分发到 `soh_pylut.runners.hpo.run_hpo`。
具名方案通过 `dlhpo --config-name=hpo/soh_mlp` 选择，详见 [HPO 模块文档](run_hpo.md)。

`cli.run_experiment()` 使用内部操作名 `experiment`，默认加载 `experiment.yaml`；
`OPERATIONS["experiment"]` 分发到 `soh_pylut.runners.experiment.run_experiment`。
六模型单 seed 训练清单通过 `dlrun --config-name=experiment/soh_baseline` 选择。
包含损失权重搜索、独立多 seed 训练及两组最佳 checkpoint 评价的完整流程使用
[`workflows/baseline/run.py`](../Component_Description/baseline_experiment.md)，不由公共 CLI 自动展开。
单次压缩可通过 `dlrun` 的通用 `compress` job 或 Python 调用；
网格压缩和统一评价走 [`workflows/compression/run.py`](../Component_Description/model_compression.md)。
该阶段脚本独立解析参数，支持 `--resume`，不支持公共 CLI 的 `--validate-only`；
当前未注册独立的 `dlcompress` 命令。
`continue` 策略下即使正常返回，整体 `status: failed` 仍对应 CLI 退出码 `1`；详见 [实验编排模块文档](run_experiment.md)。

## 3. 参数解析

终端的 shell 按其分词和引号规则处理参数，Python 通过 `sys.argv` 接收字符串列表，并非简单按所有空格切分。

例如：

```bash
uv run dlbuild-data --config-name=build_dataset dataset_build.seed=42
```

`sys.argv[1:]` 为：

```python
[
    "--config-name=build_dataset",
    "dataset_build.seed=42",
]
```

`_parse_arguments()` 将其分为：

- `config_name`：主配置名称，默认等于操作名称。
- `overrides`：交给 Hydra 的覆盖表达式列表。
- `validation_only`：是否指定 `--validate-only`。

`--config-name` 只选择配置，不改变实际调用的操作。

## 4. 配置组合与转换

`_run()` 复用 `utils.config.compose_config()`，将仓库下的 `configs/` 设为搜索目录：

```python
compose_config(
    config_dir=context.root / "configs",
    config_name=config_name,
    overrides=overrides,
)
```

该工具函数在 Hydra 配置目录上下文中调用 `compose()`，加载 defaults、应用覆盖并解析覆盖值的类型。
例如 `dataset_build.seed=42` 中的值会成为整数，而不是字符串。

返回的 `DictConfig` 仍是配置容器，插值通常按访问需要解析。

随后：

```python
payload = to_plain_dict(cfg)
```

将其转换为普通 Python 字典，默认解析 OmegaConf 插值。

需要区分：

| 操作                | 结果                           |
| ------------------- | ------------------------------ |
| `compose()`       | 组合后的 `DictConfig`        |
| `to_plain_dict()` | 普通字典及内置类型的值         |
| `instantiate()`   | 根据 `_target_` 构建实际组件 |

因此，`to_plain_dict()` 不会创建模型、DataModule 或 Task。
字典中的 `_target_` 仍是字符串，由后续组件构建代码处理。

四个根级主配置作为公共默认配置。新增任务应在对应目录保存具名方案，并用 `--config-name` 选择，而不是改写默认配置中的任务参数。
目录归属、继承语法及示例见 [配置开发参考](configuration.md)。

## 5. 实际函数分发

`OPERATIONS` 保存操作名称到模块、函数的映射。
`_execute()` 动态导入目标，再调用：

```python
loaded_module = importlib.import_module(module)
handler = getattr(loaded_module, function)

return handler(cfg, context=context)
```

在命令行路径中，handler 收到的是已组合并转换的配置字典，可直接读取字段：

```python
seed = cfg["run"]["seed"]
```

配置中的组件描述仍需实例化，不能直接当作组件调用。

## 6. RepositoryContext

`context` 提供配置之外的运行位置与路径策略：

| 字段                     | 含义                 |
| ------------------------ | -------------------- |
| `root`                 | 仓库根目录           |
| `cwd`                  | 调用时的工作目录     |
| `markers`              | 仓库标识文件和目录   |
| `config_overrides`     | 此次命令的覆盖表达式 |

当前 CLI 要求从仓库根目录执行。
创建 RepositoryContext 不会创建训练输出目录。

## 7. 调用与输出方式

- 命令行调用：组合配置，执行 handler，将结果打印为 YAML；成功时返回 `None`，非成功状态退出码为 `1`。
- Python 调用：传入 `cfg`，直接返回 handler 的结果，不解析命令行参数，`context` 为 `None`。
- Python 直接传入普通字典时，不会重新组合配置或解析其中的插值。
- `--validate-only` 当前仅组合并输出配置，不调用 handler，也不实例化组件，不能证明业务执行链路可用。

CLI 不统一捕获业务异常，异常继续向调用方传播。
