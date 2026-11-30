# 已完成模块与组件文档索引

## 1. 用途

本文件是框架模块文档与项目组件文档的统一入口，
只记录文档链接、覆盖范围和内容摘要。

模板框架架构见 [ARCHITECTURE.md](../ARCHITECTURE.md)，
具体项目总体架构见 [PROJECT_ARCHITECTURE.md](../PROJECT_ARCHITECTURE.md)，
代码编写原则与上下文使用约定见 [AGENTS.md](../AGENTS.md)。

两份架构文档提供设计上下文，不作为本索引中的已完成模块或组件条目。
项目架构区分当前实现与目标设计，未明确实现的部分不代表组件已经可用。

本索引登记的模块与组件详细文档按职责分为两类：

- `Module_Description/`：框架机制、公共接口和扩展约定。
- `Component_Description/`：项目中具体数据、模型、监督目标等组件的实现与使用。

新增文档按职责归类，不按开发时间区分“原有”和“新增”。
框架通用能力的后续扩展仍归入框架模块文档。

本文件只负责导航，不重复接口细节，不保存任务清单、执行日志或实验记录。

## 2. 框架模块文档

| 文档                                             | 覆盖模块        | 说明范围                                             |
| ------------------------------------------------ | --------------- | ---------------------------------------------------- |
| [cli.md](Module_Description/cli.md)               | `cli.py`      | 命令入口、参数解析、Hydra 配置组合、上下文与函数分发 |
| [data_build.md](Module_Description/data_build.md) | `data_build/` | 数据构建配置、Builder 流程、Adapter 接口与输出格式   |
| [configuration.md](Module_Description/configuration.md) | `configs/` | 配置职责、组合约定与深度学习任务扩展开发说明 |
| [run_train.md](Module_Description/run_train.md) | `runners/`、`runtime/`、训练组件与 `tracking/` | 单次训练编排、组件契约、变换流水线、组合损失及新任务开发与验收 |
| [run_hpo.md](Module_Description/run_hpo.md) | `runners/hpo.py`、`hpo/` | Optuna 单目标串行搜索、任务分发、配置覆盖、结果保存及搜索边界 |
| [run_experiment.md](Module_Description/run_experiment.md) | `runners/experiment.py`、`runners/compress.py`、`experiments/results.py` | train/HPO/compress 任务清单、配置覆盖、按 job 续跑、进度显示与异常策略 |

登记到本节的文档应有实际正文，
准确说明已经实现的能力、采用的设计和使用方式。
“已完成”指文档已有正文，不代表覆盖模块的全部能力已经实现或通过端到端验证；接口约定与实现限制以正文为准。

## 3. 项目组件文档

本节登记 `Component_Description/` 下的具体组件文档。

| 文档 | 对应组件 | 内容摘要 |
| --- | --- | --- |
| [soh_data.md](Component_Description/soh_data.md) | `data_build/adapters/soh.py`、`data_build/{schema,processing,splits,storage}.py`、`data/datasets.py` | 四源单独选择、清洗与 per-CSV 归一化、电池级划分、六字段 pair NPZ 读写，以及训练接入与追溯限制 |
| [soh_models.md](Component_Description/soh_models.md) | `data/datasets.py`、`modeling/{mlp,cnn,transformer,physics}.py`、`modeling/layers/`、`evaluation/evaluator.py` | HUST 六模型、训练接入、样本级回归指标及最佳 checkpoint 评价 |
| [soh_physics_training.md](Component_Description/soh_physics_training.md) | `tasks/{losses,physics_task,metrics,schedulers}.py`、`modeling/physics.py` | PINN/PIKAN 输入自动微分、pair 损失、双优化器、参考 LR、验证和恢复边界 |
| [baseline_experiment.md](Component_Description/baseline_experiment.md) | `workflows/baseline/{run,stage}.py`、`configs/workflow/soh_baseline.yaml`、`evaluation/{evaluator,trajectory,knee}.py` | 数据集通用 HPO 损失权重搜索、六模型多 seed 批量训练及续跑，统一汇总回归、拐点/动力学指标与模型体积，输出 `trained_models.yaml` |
| [model_compression.md](Component_Description/model_compression.md) | `compression/`、活动边/紧凑/LUT 模型、`evaluation/compression.py`、`runners/compress.py`、`workflows/compression/{run,stage}.py`、`configs/workflow/soh_compression.yaml` | 单次无训练转换、148 组合多子网格（仅剪枝/仅量化/Float LUT/M×R×B 量化 LUT）、密集基线对比、体积与退化汇总 |
| [lut_postcalibration.md](Component_Description/lut_postcalibration.md) | `data/{views,postcalibration}.py`、`tasks/postcalibration_task.py`、`evaluation/postcalibration.py`、`workflows/postcalibration/{common,run_grid,run_battery_budget,run_label_budget,run_wrong_physics,run_evaluate}.py`、`configs/postcalibrate.yaml`、`configs/matrix/soh_postcalibration_*.yaml`、`configs/workflow/soh_postcalibration_*.yaml` | 单次剪枝与量化校准、统一三池加载、五步矩阵后校准脚本（105 主网格、电池块数/标签比例预算、错误物理负对照、Val/Test 统一评价与汇总） |
| [mcu_deployment.md](Component_Description/mcu_deployment.md) | `deployment/`、`runners/deploy.py`、`evaluation/deployment.py`、`workflows/deployment/{run,stage}.py`、`configs/deploy.yaml`、`configs/workflow/soh_deployment.yaml` | 五类表示（含纯量化 `quantized_compact`）C 导出、B4 nibble 打包、三级 MCU 体积核算、宿主机/Wokwi/本地硬件测速与按压缩类别筛选编排 |

同一数据流程或紧密关联的组件可以集中说明，
不要求为每个源码文件建立独立文档。

## 4. 当前已有但尚未成文的文件

当前无已登记的空文档占位。
后续文档有实际正文后再纳入索引，不将空文件或尚未实现的设计登记为已完成能力。

## 5. 索引维护约定

- 新增框架模块文档或项目组件文档时，在对应分区补充链接、覆盖范围和简要说明。
- 根据文档职责归类，不因实现时间较晚就统一归入项目组件文档。
- 文档只覆盖部分能力时，明确实际覆盖范围。
- 摘要只说明文档内容，不复制配置、接口定义或完整设计。
- 文档重命名、移动或删除时，同步修改链接。
- 仅修改正文局部细节且摘要仍准确时，不必更新索引。
- 不因存在源码文件、空文档或架构设计就登记为完成。
- 实现情况、验证边界和已知限制记录在对应正文中，不在索引中维护第二份状态。

登记条目采用以下格式：

| 文档 | 对应模块或组件 | 内容摘要 |
| ---- | -------------- | -------- |
| 文档链接 | 源码目录或组件名称 | 已实现职责、关键设计和使用内容的简述 |
