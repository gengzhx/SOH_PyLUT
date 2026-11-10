# SOH_PyLUT 项目总体架构设计

## 1. 文档范围与当前状态

本文记录 SOH_PyLUT 的项目目标、业务流程、组件协作和关键设计决策。
模板框架的公共主干、依赖方向和扩展边界见 [ARCHITECTURE.md](ARCHITECTURE.md)，不在本文重复定义。

当前仓库已使用 `soh-pylut` 项目名和 `soh_pylut` Python 包名，
源码与配置仍以模板提供的 synthetic 回归示例为主。
具体业务目标、真实数据的输入输出语义和项目验收标准尚未在现有源码与配置中确定。
下文描述可以从当前实现确认的示例结构，不将其视为已确定的业务方案或已通过的项目验证。

本项目维护一份本文档；模型变体和训练配方共用总体架构，
不因增加一个组件或一组配置就新建总体架构文档。
具体组件说明通过 [模块与组件文档索引](docs/Completed_Module.md) 查阅。

## 2. 项目目标与边界

当前示例使用合成特征预测单个连续目标，用于提供数据构建、训练、搜索和实验编排的接入样例。
输入特征及目标由 `SyntheticAdapter` 生成，不具有已确认的真实业务含义。
示例配置包含回归损失及 MAE、RMSE 指标，但这些设置不等同于具体项目的评估协议。

项目需求明确后，应在本文补充：

- 问题定义：业务或研究问题、任务类型和预期交付形式。
- 输入与输出：真实数据来源、样本语义、预测目标及关键约束。
- 范围与非目标：项目负责和不负责的能力，以及适用假设。
- 验收依据：评价指标、数据划分协议和支持目标达成的验证证据。

训练参数的实际取值由配置维护，本文不另行保存整套参数副本。

## 3. 总体架构与数据流

当前 synthetic 示例的组件连接如下：

```text
数据构建配置 → SyntheticAdapter → 已保存的划分、统计量和数据清单
    → TemplateDataModule → SyntheticDataset → 特征变换 → DictCollator
    → MLPRegressor → SupervisedTask / OutputObjective
    → run_train → 模型选择、测试与本地结果

搜索配置 → run_hpo → synthetic 训练配置 → run_train
实验配置 → run_experiment → train / hpo job → 共用上述入口
```

数据构建与训练读取分离；训练阶段消费已保存的数据划分和训练集统计量，
不重新划分数据或拟合标准化参数。
模型只产生预测，监督目标和优化过程交给 Task；HPO 和实验编排不复制训练实现。
这些连接沿用 [框架架构](ARCHITECTURE.md) 和
[单次训练契约](docs/Module_Description/run_train.md)，不另外定义训练主干。

## 4. 组件划分与协作

| 组件或组件组 | 当前职责与协作 | 源码位置（相对于 `src/soh_pylut/`） |
| --- | --- | --- |
| `SyntheticAdapter` | 生成合成样本、划分数据、计算训练集统计量并读写数据版本 | `data_build/adapters/synthetic.py` |
| `TemplateDataModule`、`SyntheticDataset`、特征变换、`DictCollator` | 读取数据版本，将样本转换为张量，应用变换并组织 batch | `data/datamodule.py`、`data/datasets.py`、`data/transforms.py`、`data/collate.py` |
| `MLPRegressor` | 从 batch 的 `x` 产生预测字典中的 `y`，不计算监督目标 | `modeling/mlp.py` |
| `SupervisedTask`、`OutputObjective`、`WeightedSumLoss` | 连接预测与 batch 的监督目标，组织损失、指标和优化过程 | `tasks/supervised_task.py`、`tasks/objectives.py`、`tasks/losses.py` |

当前示例 batch 的 `x` 为 `[B, F]`、`y` 为 `[B, 1]`，均使用 `float32`；
`sample_id` 为整型样本标识。模型输出 `y` 与监督目标形状对应。
这里仅概述跨组件连接所需的语义，具体维度取值和组件选择以配置为准。

公共接口引用 [框架模块文档](docs/Module_Description/)。
当前尚未登记项目专属组件文档；后续具体业务组件形成可用实现后，
在 [项目组件文档目录](docs/Component_Description/) 说明其实现与使用，
并更新 [文档索引](docs/Completed_Module.md)，不在本文维护完整接口细节。

## 5. 源码与配置组织

业务代码位于 `src/soh_pylut/`，配置位于 `configs/`。
当前入口及产物关系如下：

| 环节 | 配置入口 | 生产与消费关系 |
| --- | --- | --- |
| 数据构建 | `configs/build_dataset.yaml`、`configs/dataset_build/synthetic.yaml` | 生成数据版本，供训练读取；位置由 `output_root` 配置 |
| 单次训练 | `configs/training/synthetic_mlp.yaml` | 组合 `data/synthetic`、`model/mlp_medium` 和 `task/regression` 等组件配置，消费已构建数据并保存训练产物 |
| HPO | `configs/hpo/synthetic_mlp.yaml` | 引用 `training/synthetic_mlp`，覆盖采样参数并消费训练结果 |
| 实验编排 | `configs/experiment/synthetic_suite.yaml` | 组合训练和 HPO 任务，保存任务记录与实验结果 |

运行目录、checkpoint、结果文件及 tracking 的公共行为由框架拥有，
具体位置和启用方式以对应配置与模块文档为准。
配置组合方式和参数归属引用 [配置开发参考](docs/Module_Description/configuration.md)，
不在本文复制完整 YAML、公共默认值或运行日志。
真实业务所需的目录与配置按实际需求创建，不提前生成占位文件。

## 6. 关键设计决策与限制

- 复用唯一的 `run_train` 主干，避免训练、HPO 与实验编排出现不同的训练语义。
- 保持数据构建与训练读取分离，使划分和统计量能够随数据版本复用。
- 通过配置和可替换组件表达任务差异，不在公共 runner 中增加业务专属分支。
- 当前只有 synthetic 示例可以作为上述项目连接的源码与配置依据，不能据此推定真实业务方案或效果。
- 本文不声明项目验收通过；已有框架验证也不能替代具体项目的数据、模型和评估验证。
  框架当前支持范围与验证边界见对应模块文档。

项目方案形成后，在本文补充仍然有效的业务设计理由、主要替代方案和取舍，
并明确拟采用设计、当前实现与已验证范围之间的差异。
具体组件的验证结果与限制由对应组件文档维护。

本文随有效设计更新，不保存任务清单、会话历史或逐次实验记录。
文档维护规则见 [AGENTS.md](AGENTS.md)。
