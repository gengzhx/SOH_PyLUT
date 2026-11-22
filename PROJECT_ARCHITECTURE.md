# SOH_PyLUT 项目总体架构设计

## 1. 文档范围与当前状态

本文记录 SOH_PyLUT 的项目目标、目标文件架构、业务数据流、组件协作和关键设计决策，
作为后续数据处理、模型复现、压缩、后校准和论文实验开发的架构参考。
公共训练主干、框架接口和扩展约定见 [ARCHITECTURE.md](ARCHITECTURE.md)，不在本文重复定义。

公共训练路径已接入 SOH 六模型。SOH 数据构建支持
按单个来源读取特征 CSV、清洗、转换、整块电池隔离、相邻 pair 持久化和读取；
产物是三个角色的 pair NPZ 和两个公共 YAML；当前新构建版本增加 split 内 battery_index，
不包含原始电池名映射表。
SOH Dataset、六模型、物理 Task、正式配方和最佳 checkpoint 综合评价已实现。
HUST 六模型已有 CPU 及单 GPU 小规模功能验证，并接入 49 组损失权重搜索、独立 seed 训练和
最佳 checkpoint 的回归及逐电池拐点评价；当前 workflow 的两份评价 YAML 已通过 CPU fixture，
完整正式训练矩阵与性能结论仍需实际计算确认。
Compression 由包内单次无训练转换和包外两阶段工作流组成：按保留率剪枝、构建
Float/B4/B8/B16 LUT，再统一评价已落盘资产。M100 不剪枝，采样前将稠密解网络
转为保留全部边的 `CompactKAN`。默认网格的 140 个组合已在小样本 CPU 环境完成转换与评价。
剪枝微调及三位宽数据/物理/零标签校准仍归 Postcalibration。独立训练继续复用
`run_train`，但多资产校准编排仍使用旧压缩接口，当前不能启动；可选级联与完整评价
暂不能经该入口运行。具体见 [后校准组件](docs/Component_Description/lut_postcalibration.md)。
本文其余 SOH 目标架构尚未整体实现，
未明确列为当前实现的目录、模块和导出格式仍为规划，不代表验证已经通过。
按实际开发需要逐步创建文件，不预先填充空目录、空组件或占位文档。

| 范围 | 当前可确认的实现 | 目标设计 |
| --- | --- | --- |
| 公共执行 | 已有数据构建、`run_train`、训练 HPO 和串行 train/HPO/compress 实验编排 | 继续复用，不建立第二套训练主干 |
| 数据构建 | 四源适配器、XJTU/HUST 配置组；四源 fixture 通过，真实 XJTU 读回与内存重现已验证 | 按需求补充其他来源方案与全量验证 |
| 训练数据与模型 | SOH pair、六模型、物理训练及活动边紧凑/Float/量化 LUT 表示 | 执行正式矩阵，独立判断收敛、恢复与压缩效果 |
| 阶段处理 | baseline 与 compression workflow 已通过 CPU fixture 验证；独立校准训练仍走 `run_train` | 重新接通多资产校准编排后，再按预算组织正式矩阵 |
| 论文数据与资产 | 已有 `record/data/`、`record/artifacts/` 等目录 | 建立显式导出、来源关联和后续复用约定 |

实现存在不等于所有配置组合均已通过验证，框架支持范围以
[模块与组件文档索引](docs/Completed_Module.md) 中的正文和实际源码为准。
本项目只维护一份总体架构文档，不因模型变体、实验代次或训练配方增加另一份总体架构。

## 2. 项目目标与边界

项目面向锂离子电池健康状态（SOH）估计，覆盖以下五个相互衔接的业务阶段。
阶段编号只用于说明开发依赖，不作为源码、类、配置或资产的命名空间。

| 阶段 | 能力范围 | 主要交付 |
| --- | --- | --- |
| 0 数据处理与创建 | XJTU、TJU、MIT、HUST 数据清洗、统一字段、固定划分和数据版本构建 | `data/processed/` 下可用于训练的数据集 |
| 1 基础模型复现 | 六模型及功能验证已接入；正式训练与性能评价单独配置和确认 | 基础模型、训练配方和复现评价数据 |
| 2 压缩方法复现 | 结构化剪枝、LUT 构建与量化等无训练转换 | 紧凑模型、LUT、量化表示及成本数据 |
| 3 后校准训练复现 | 剪枝与量化模型数据/物理/零标签校准、标签预算、冻结后回归与拐点评价 | 后校准模型资产和完整恢复效果数据 |
| 4 论文实验复现 | 对比、消融、负对照、机制、动力学与统计分析 | 论文数据、图表和分析说明 |

行为复现以本地 PhyLUT-SOH 参考项目的 R32 路线实现为依据，
但项目文件结构按稳定职责、算法和实验目的命名，不携带路线或历史产物编号。
压缩采样布局、B4/B8/B16、舍入、域来源和活动边前向沿用 R32 相关语义；
当前剪枝按单次保留率回溯构造可达图，不等同于 R32 固定配额嵌套图。
`lut-kan` 只参考边提取、采样、量化、插值小函数的组织，不采用其分段量化语义。
参考实现的版本、许可、实际采用内容和本地差异应在采用时登记，导航约定见
[reference_code/INDEX.md](reference_code/INDEX.md)。参考项目不是运行依赖，其历史结果不能代替本项目验证。
数据清洗与转换以其内嵌 PIKAN 的 dataloader 为基础，但 3σ 不判定循环坐标，
划分改为整块电池隔离，避免同一电池或循环端点跨 Train/Val/Test。
通过 `source.dataset/root` 每次选择一个来源，独立输出到配置的 `output_root`。

当前构建输入已确定为 16 个健康特征与一个零基 CSV 行序坐标，前者与后者逐 CSV
归一化后组成 17 维输入；capacity 除以来源额定容量得到比例单位的 SOH。
保存的 `x1/x2` 为 `[P,17]`、`y1/y2` 为 `[P,1]`，均为 float32；
`cycle_index1/2` 为 `[P]` 的 int64 原始行序，不代表来源设备的实际循环编号。
训练 batch 保留六核心字段、可选 battery_index，并增加 split 内 sample_id；
模型返回 `y[B,1]`。
普通模型训练及全部模型回归评价使用 x1/y1；物理训练消费同电池完整 pair。
新构建版本增加 split 内 battery_index[P] int64，供评价时合并双端点、
去重并补齐最后一个循环，不包含跨版本稳定的原始电池名。
旧版六字段 NPZ 仍可训练，但不能直接用于逐电池拐点评价。
详细协议见 [SOH 数据组件](docs/Component_Description/soh_data.md)。

四源数据准备不自动意味着执行四数据集与全部模型、压缩因素的笛卡尔积。
各源清洗规则、训练范围、实验预算和部署目标由对应配置与任务需求明确。
参考路径以已提取特征的 CSV 为输入；若扩展到原始充放电曲线的特征提取，应显式定义该数据构建环节。
参数实际取值以配置为准，本文不复制维护整套训练参数或实验矩阵。

## 3. 总体架构与数据流

项目采用“包内实现能力、包外组织阶段、训练数据独立保存、论文数据与资产分类归档”的组织方式。

```text
特征 CSV（当前 XJTU 位于 data/interim/XJTU_data）+ 数据构建配置
    → 现有构建 CLI 调用 data_build/，按 source.dataset 分发
    → 逐 CSV 清洗、全轨迹归一化、按电池分组、物化相邻 pair
    → data/processed/<version>/（只包含所选数据集的 split NPZ 与公共 YAML）

训练数据版本 + 配置 + 可选上游模型资产
    → workflows/ 或现有 CLI
    → run_train / run_hpo / run_experiment
    → DataModule / Model / Task
    → runs/ 中的训练现场与结果

基础 PIKAN checkpoint + 同一训练目录的 config.yaml + workflow 配置
    → workflows/compression/ 展开 M/R/B → 每个组合调用 run_compress，只做转换
    → 单次资产 + 网格资产索引 → 重载后按指定 split 统一评价 → runs/ 中的汇总
    → 后续按需显式归档至 record/artifacts/

紧凑/量化资产 + 固定标签视图（以下多资产阶段编排暂未重新接通）
    → workflows/postcalibration/ → run_postcalibration → run_train
    → 可选从校准后的紧凑父资产重新调用纯压缩转换及 LUT 校准
    → 冻结全部资产 → 完整 Val/Test 回归、逐电池轨迹与拐点评价

冻结模型资产 + 指定评价数据与协议
    → workflows/evaluation/ 调用 evaluation/
    → runs/ 中的评价记录
    → 显式导出论文数据至 record/data/
    → workflows/paper/ 生成 record/draw/ 图表和 record/note/ 分析
```

上述 SOH 构建及六模型训练链已实现，SOH 配方默认为正式预算；
小规模验证通过同一路径覆盖预算，不另行维护 smoke 配置。
`workflows/baseline/run.py` 在公共 train/HPO 能力之上组织完整基线实验，
`stage.py` 加载独立的搜索和六模型训练清单。搜索结束后只传递各模型的最优系数，
每个最终 seed 独立调用公共实验 runner。随后使用原 Task 对两组最佳 checkpoint
重算回归指标及逐电池拐点误差，分别保存 YAML，不输出轨迹或跨 seed 排名。
配置、续跑与产物契约见 [正式基线实验](docs/Component_Description/baseline_experiment.md)。
`src/soh_pylut/runners/compress.py` 从源训练快照重建模型并确定数据版本，
只读 Train 的必要输入，每次保存一个最终资产；也可由 `dlrun` 的通用 `type: compress` job 调用。
`workflows/compression/{run,stage}.py` 负责网格、资产索引、阶段级续跑及统一评价，
只在网格完成后打开指定评价 split，不经 `run_experiment` 或 HPO。
剪枝微调配方 `training/soh_pruned_pikan` 保留独立 `dltrain` 能力。
研究 bundle 保存完整 DDMM 和自包含的模型配置/权重，量化表使用真实整数编码落盘；
当前保存至 `runs/`，不自动导出 `record/`。论文归档及统一 record 资产索引仍为目标。
具体协议、B16 数值边界、PyTorch 边界梯度和支持范围见
[模型压缩](docs/Component_Description/model_compression.md)。SOH 六模型的激活、初始化、损失和
优化语义已独立对齐，组件及验证边界见 [SOH 六模型](docs/Component_Description/soh_models.md)。

## 4. 项目根目录

以下为目标职责结构，不因架构规划搬迁已有运行结果。

```text
SOH_PyLUT/
├── src/soh_pylut/                  # 可复用实现与公共框架
├── workflows/                     # 各阶段处理入口
├── configs/                       # 参数、组件组合和实验方案
├── data/
│   ├── raw/                       # 外部输入文件
│   ├── interim/                   # 当前特征 CSV 输入及可选中间缓存
│   └── processed/                 # 训练、微调和后校准数据集
├── runs/                          # 各次运行的完整现场
├── record/
│   ├── data/                      # 仅用于论文分析、绘图和写作的数据
│   ├── artifacts/                 # 可复用模型和压缩资产
│   ├── draw/                      # 论文图表
│   └── note/                      # 分析说明、结论和限制
├── docs/
│   ├── Module_Description/        # 公共框架机制
│   ├── Component_Description/     # 具体 SOH 组件
│   └── Completed_Module.md
├── scripts/                       # 项目初始化、维护等辅助工具
├── reference_code/                # 只读参考实现，不作为运行依赖
├── AGENTS.md
├── ARCHITECTURE.md
├── PROJECT_ARCHITECTURE.md
├── README.md
├── pyproject.toml
└── uv.lock
```

`workflows/` 组织研究阶段，`scripts/` 维护项目本身，两者不承载可复用算法。

## 5. 包内组件结构与职责

### 5.1 目标源码结构

```text
src/soh_pylut/
├── cli.py
├── data_build/
│   ├── builder.py                  # 公共构建流程
│   ├── adapters/
│   │   ├── base.py
│   │   └── soh.py                  # SOH 流程接入现有 DatasetAdapter
│   ├── schema.py                   # 已实现：特征顺序与内存数据结构
│   ├── processing.py               # 四种来源共用的 PIKAN 清洗与转换
│   ├── splits.py                   # 按 battery_id 分角色并归类电池轨迹
│   └── storage.py                  # pair 六核心字段及 battery_index 的 NPZ 写入与读回
├── data/
│   ├── datamodule.py               # 通用 DataModule
│   ├── datasets.py                 # 已实现：SOH 相邻 pair；单循环/轨迹视图按需扩展
│   ├── transforms.py
│   ├── collate.py
│   ├── views.py                    # 已实现：固定电池/循环端点标签授权视图
│   └── postcalibration.py          # 已实现：不读 Test 的双池训练 DataModule
├── modeling/
│   ├── adapters.py                 # 已实现：张量网络到字典 I/O 的轻量适配
│   ├── loading.py                  # 已实现：显式完整权重初始化，不恢复 optimizer
│   ├── layers/
│   │   ├── bspline_kan.py
│   │   ├── active_edges.py         # 已实现：紧凑 KAN/LUT 共用图及目标分段归约
│   │   ├── lut.py                  # 查表、插值和边界处理
│   │   └── quantization.py         # 硬量化与 STE 基础算子
│   ├── mlp.py
│   ├── cnn.py
│   ├── transformer.py
│   ├── physics.py                  # 已实现：PINN/PIKAN 共用双网络容器
│   ├── compact_pikan.py            # active-edge 紧凑表示
│   └── lut_pikan.py
├── tasks/
│   ├── supervised_task.py
│   ├── objectives.py
│   ├── physics_task.py
│   ├── metrics.py                  # 已实现：样本级回归统计
│   ├── schedulers.py               # 已实现：参考 warmup/cosine 语义
│   ├── postcalibration_task.py     # 已实现：剪枝及量化校准，冻结 DDMM
│   └── losses.py                   # 已实现：PINN/PIKAN 输入自动微分与 pair 物理损失
├── compression/
│   ├── pruning.py                  # 重要性、mask 和紧凑图转换
│   ├── domains.py                  # 训练数据上的激活域采集
│   ├── lut_builder.py
│   ├── quantization.py             # 表项转换，复用基础量化算子
│   ├── cost.py
│   └── artifacts.py                # 压缩资产的保存与读取
├── evaluation/
│   ├── evaluator.py                # 已实现：Task/checkpoint 评价、双端点轨迹收集
│   ├── trajectory.py               # 已实现：逐电池指标汇总与跨 seed 通用统计
│   ├── knee.py                     # 已接入：连续铰链拟合的百分比拐点误差
│   ├── compression.py              # 已实现：压缩表示指标、clamp 与整数 oracle 诊断
│   ├── regression.py
│   ├── dynamics.py
│   ├── statistics.py
│   └── export.py
├── runners/                        # train/HPO/compress/postcalibrate/experiment 编排
├── experiments/                    # 保留实验结果能力
├── runtime/
├── tracking/
├── hpo/
├── utils/
└── tests/                          # 沿用当前测试位置
```

该结构划分职责，不要求一文件一组件。PINN、PIKAN 的公共网络和物理计算、
不同后校准方法的共同优化步骤应复用，只有确有差异时才拆分实现。
KAN 直接由 `modeling/layers/bspline_kan.py` 和模型配置组合，不重复包装。

### 5.2 生产者与消费者边界

| 模块 | 负责 | 不负责 |
| --- | --- | --- |
| `data_build/` | 清洗、字段映射、固定划分、统计与持久化 | 训练期间重建数据 |
| `data/` | 数据读取、Dataset、预处理、组批及权限视图 | 决定训练算法和实验矩阵 |
| `modeling/` | 网络及紧凑、LUT 表示的前向计算和 I/O 适配 | optimizer、训练循环和结果目录 |
| `tasks/` | loss、metric、梯度、优化器和训练步骤 | 外部实验调度 |
| `compression/` | 从已有模型生成剪枝图、LUT 和量化表示 | 另一套微调训练循环 |
| `evaluation/` | 回归、动力学、成本相关结果及统计分析 | 根据 Test 反馈选择模型 |
| `runners/`、`runtime/`、`tracking/` | 沿用公共框架职责 | SOH 数据、模型或路线专属分支 |

压缩转换允许依赖模型实现及其基础算子，模型前向不反向依赖阶段脚本或压缩编排。
基础量化数学规则只有一个实现，离线表项转换和模型硬前向共同复用，避免出现两套舍入或截断语义。
模型成本计算归 `compression/cost.py`，评价入口消费其结果，不重新定义成本口径。

不建立独立的后校准训练框架：模型在 `modeling/`，数据视图在 `data/`，
优化算法在 `tasks/`，完整配方在 `configs/training/`。
PINN/PIKAN 的多优化器和物理自动微分由 Task 及 Trainer 配置处理，
训练、验证和测试的梯度需求应显式验证，不能直接套用普通回归的无梯度路径。
单次训练的公共契约见 [run_train 模块文档](docs/Module_Description/run_train.md)。

## 6. 包外阶段处理程序

```text
workflows/
├── data_preparation/
│   ├── build.py                    # 组织四源构建，调用统一构建入口
│   └── summarize.py                # 清洗和数据质量汇总
├── baseline/
│   ├── run.py                      # 已实现：串联搜索、独立 seed 训练和分组评价
│   └── stage.py                    # 已实现：配置快照、阶段执行、最佳 checkpoint 评价汇总
├── compression/
│   ├── run.py                      # 已实现：串联网格转换和统一评价
│   └── stage.py                    # 已实现：配置快照、资产索引、阶段级续跑和评价表
├── postcalibration/
│   ├── prepare_views.py            # 已实现：固定标签预算摘要，不训练
│   └── run.py                      # 阶段入口暂不可运行：仍依赖旧资产接口
├── evaluation/
│   ├── regression.py
│   ├── dynamics.py
│   └── compression_cost.py
└── paper/
    ├── summarize.py
    ├── plot.py
    └── export.py
```

阶段入口读取配置、确定数据版本和上游资产、调用包内能力、记录运行结果，
并按用途显式导出论文数据或可复用资产。
已有 CLI 可以直接完成的简单操作不强制增加纯转发脚本。

- 阶段脚本从仓库环境调用 `soh_pylut`，不复制 loss、metric、剪枝或量化算法。
- 基础训练、剪枝微调和后校准最终均调用 `run_train`，不在脚本中另写 epoch/batch 循环。
- 参数来自配置，脚本不硬编码模型规模、seed、训练预算和数据集路径。
- 跨阶段通过明确的结果、数据或资产引用衔接，不通过其他脚本的全局变量传递状态。
- 可复用逻辑放回包内，不以相互导入阶段脚本代替组件接口。
- 搜索与模型选择只使用相应验证角色，按配置关闭候选训练后的 Test；确定评价对象后再执行正式评价。
- 零训练转换和评价不伪装成零 epoch 的训练，不隐式构造无关数据角色。

当前 `run_experiment` 已支持串行 `train`、`hpo`、`compress` job 及指定目录按 job 续跑，
但仍不支持通用任务依赖图和自动多 seed 矩阵展开。
多阶段串联、跨阶段交接（如搜索结果向多 seed 训练传递）及论文统计导出由 `workflows/` 组织；
压缩网格由 `workflows/compression/` 展开，不由公共实验 runner 展开；每个组合
由包内 `runners/compress.py` 单次转换。网格全部完成后才写资产索引；
续跑有索引时只重做评价，无索引时重跑整网格。
后校准脚本仍调用依赖旧资产接口的 `runners/postcalibrate.py`，当前导入失败；
单次剪枝/量化校准入口仍是 `dltrain`，不扩展通用 job 依赖机制。
当前编排行为见 [run_experiment 模块文档](docs/Module_Description/run_experiment.md)。

## 7. 配置组织与参数归属

保留 `configs/build_dataset.yaml`、`train.yaml`、`compress.yaml`、`hpo.yaml`、`experiment.yaml` 公共入口。
业务任务通过具名方案组合组件，不改写共享默认值。
当前 `dataset_build/XJTU.yaml`、`HUST.yaml` 可作为组配置通过
`dlbuild-data dataset_build=XJTU` 或 `dataset_build=HUST` 使用；
它们不继承 `/build_dataset`，不能直接当作 `--config-name` 主配置。
下表注明“已有”的为实际入口，其余尚不存在的配置名称和目录仍为规划，
只有消费接口实现后才可执行。

| 配置位置 | 目标职责与示例 |
| --- | --- |
| `dataset_build/` | 已有 XJTU、HUST 组配置；SOH 通过 source.dataset/root 选择来源，split.train/val/test 和 seed 决定电池划分 |
| `data/` | `soh_hust_pairs.yaml` 负责基础训练，`soh_postcalibration.yaml` 负责标签授权与双池训练 |
| `model/` | 六种基础模型、紧凑 PIKAN、LUT PIKAN 与自包含资产加载（`soh_asset.yaml`）的接口适配 |
| `task/` | SOH common/regression/physics 与 postcalibration 目标、优化及选择配置 |
| `training/` | 六模型配方及 `soh_pruned_pikan`、`soh_lut_postcalibration`；后两者显式注入 model.manifest_path |
| `hpo/` | 已有 PINN/PIKAN 的 49 组损失权重网格，按验证 MSE 选参 |
| `compression/` | `soh_pikan.yaml` 继承 `/compress`；一次转换的源 checkpoint 与单值 M/R/B、域和转换资源 |
| `postcalibration/` | `soh_pikan`、`soh_few_battery` 与显式先验对照 `soh_physics_anchor`；声明资产、方法、训练电池数量/编号及选择 seed、标签比例、双池范围、级联及完整评价 |
| `evaluation/` | 评价资产、数据角色、指标、统计和导出方案 |
| `experiment/` | `dlrun` 清单：`soh_baseline.yaml`（六模型训练）、`soh_loss_search.yaml`（两项 HPO）；`soh_compression.yaml` 的压缩 HPO 配方尚缺 |
| `workflow/` | `soh_baseline` 与 `soh_compression` 已接入；压缩在此定义网格与评价，`soh_postcalibration` 的阶段引用尚未接入 |
| `trainer/`、`callbacks/` | Trainer 行为、checkpoint、早停及训练事件 |
| `runtime/`、`tracking/` | 运行资源、设备精度和记录方式 |

实验以目的命名，例如 `baseline_comparison`、`pruning_tradeoff`、`representation_tradeoff`、
`label_budget`、`battery_budget`、`wrong_physics_control`、`recovery_landscape`、
`layer_oracles`、`deployment_pareto`。命名示例不表示全部实验或部署范围已经确定。

同一参数只有一个拥有者；其他方案通过组合、插值或资产引用消费，不重复维护副本。
压缩资产的图、域和位宽由重建模型配置承载，选取候选和追溯 M/R/B 则使用 workflow 索引和单次操作快照。
新 SOH 构建配置仍通过现有 `adapter/source/split/statistics` 接口接入，
不能直接复制参考项目的额外顶层字段并假设当前 Builder 已支持。
具名操作入口与组件组配置的组合方式见 [配置开发参考](docs/Module_Description/configuration.md)。

## 8. 训练数据与论文数据

### 8.1 训练数据集

```text
data/
├── raw/
│   ├── HUST_data/
│   ├── MIT_data/
│   ├── XJTU_data/
│   └── TJU_data/
├── interim/                        # 当前构建使用的已提取特征 CSV
│   ├── HUST_data/
│   ├── MIT_data/
│   ├── XJTU_data/
│   └── TJU_data/
└── processed/
    └── <version>/                  # 一个来源的独立数据版本
        ├── dataset.yaml
        ├── statistics.yaml
        ├── train/train.npz
        ├── val/val.npz
        └── test/test.npz
```

`raw/` 的来源子目录是输入组织规划，不是当前已提供的数据或构建前提；
`source.root` 才是实际输入目录。以上 `processed/` 是当前 SOH Adapter 的输出格式，
不改变其他 Adapter 的存储格式。
`dataset.yaml`、`statistics.yaml` 继续由公共 Builder 管理，
SOH Adapter 仅写入三个 split NPZ；没有单独的 schema、来源、清洗、归一化参数或索引文件，
split 内电池轨迹编号直接位于 NPZ 的 battery_index 字段。
公共构建行为见 [data_build 模块文档](docs/Module_Description/data_build.md)。

- `raw/` 是本项目接收的外部输入，可以是特征 CSV，不自动表示原始测试波形；保留来源文件，不原位清洗。
- 训练、微调和后校准以 `data/processed/<version>/` 为数据版本输入，具体消费组件仍需接入；
  `interim/` 的特征 CSV 是构建输入，不替代固定划分后的版本，论文表格也不是训练依据。
- pair 数组保存两个端点的原始行序及新版本的 split 内 battery_index；
  来源限定的 battery_id 和特征顺序仍仅在构建源码/内存中定义，不保存原始电池名映射。
  含 battery_index 的 NPZ 可以开展角色内逐电池完整轨迹评价，不能据此建立跨角色身份关联。
- 四源共享基于 PIKAN 的清洗与转换；3σ 只判定健康特征和 capacity，不判定 cycle index。
  来源类确定来源类型和容量基准，TJU 另按 CSV 父目录区分子集；每次构建只调用所选来源类。
- 同一 CSV 内构造清洗后相邻 pair，不跨轨迹拼接；原始行序间隔可由两个 cycle_index 相减得到。
- 划分和预处理参数在构建时固定，训练时不重新划分或重新拟合。
- 当前先按来源限定的 battery_id 和配置比例/seed 分配整块电池角色，再构造角色内的 pair，
  Train/Val/Test 电池及循环端点不交叉。比例针对电池数量，不再使用参考的 pair 级切分。
  当前身份按来源和相对 CSV 路径确定，不自动识别被拆分为多个文件的同一物理电池。
- 参考 per-CSV min-max 使用完整离线轨迹统计，与模板 train-only 统计量不是同一协议；
  当前只保存方法摘要，不保存极值，不能伪装成 train-only 或宣称在线可用。
- `dataset.yaml` 保存配置和输出文件摘要，不包含来源 CSV 摘要、各角色电池名单或代码版本；
  `statistics.yaml` 保存训练电池/pair 数量与已归一化摘要，不是标准化参数集。
- 基础训练 Reader 仍一次读取三个角色。后校准专用 DataModule 只读取 Train/Val；
  零标签路径不索引 y，监督路径按固定电池/端点权限提供标签，Test 只在资产冻结后评价。
  训练可先按精确数量或显式 battery_index 选电池，默认将监督/物理池共同限制在该集合，
  也可显式使用完整 Train 物理池作少标签对照。Train 选择不作用于原 Val/Test；
  有标签方法默认以完整 Val 选模，零标签方法只读取原 Val 输入。
  非零预算的准备过程会读取 split 整块 y 数组，但不将未授权真实值传给训练；
  预算只描述当前校准步骤，不包括预训练或上游恢复，详见后校准组件。

训练数据集仍保存在 `data/processed/`，不因增加 `record/` 归档修改现有数据根目录或路径保护。
具体数组契约、归一化范围、读取接口及验证边界见
[SOH 数据组件](docs/Component_Description/soh_data.md)，不绕过公共 Builder 隐藏协议差异。

### 8.2 论文写作数据

```text
record/data/
├── baseline_comparison/<export-id>/
├── pruning_tradeoff/<export-id>/
├── representation_tradeoff/<export-id>/
├── postcalibration/<export-id>/
└── mechanism_analysis/<export-id>/
```

每次导出按实际需要包含 `manifest.yaml`、`per_battery_metrics.csv`、`summary.csv`、
`paired_comparisons.csv` 和 `curves/` 等文件，只保存用于论文分析、绘图和写作的数据。
这里不保存完整训练数据集，也不另行维护训练划分和预处理参数的权威副本。

论文数据应关联来源运行、数据版本与 split、模型资产、配置和代码版本、指标单位、
聚合层级、筛选条件及统计方法。重新计算采用新的导出身份，不静默覆盖或手工改数。
后续训练和校准读取训练数据及模型资产，不反向消费论文汇总表作为训练依据。

## 9. 可复用资产与运行现场

### 9.1 模型资产

```text
record/artifacts/
├── INDEX.md
├── models/<asset-id>/
├── pruned_models/<asset-id>/
├── lut_models/<asset-id>/
└── calibrated_models/<asset-id>/
```

每个资产目录以 `manifest.yaml` 描述自身，按用途保存权重、模型配置、active-edge 图、
LUT、域和量化编码等必要文件。文件格式由相应生产者与消费者共同定义，不要求所有资产采用相同布局。
当前压缩 manifest 只含 `model` 和 `weights`，不含校验摘要或 provenance；
下表是归档时应按需补齐的信息，不是现行压缩 manifest 的字段表。

| 资产信息 | 用途 |
| --- | --- |
| 模型结构和必要权重 | 重建基础或后校准模型 |
| mask、active-edge 图和节点顺序 | 重建紧凑执行图，而不只是恢复稠密模型中的零权重 |
| LUT、域、位宽、舍入规则、编码和缩放参数 | 重建一致的压缩前向 |
| 后续任务必需的 DDMM 等组件 | 支持物理后校准，而不只支持推理 |
| 数据版本、split 和预处理引用 | 保持输入语义和统计归属一致 |
| 上游资产、来源运行、配置及代码版本 | 追溯生成过程 |
| 已验证用途、结果引用和限制 | 区分推理、后校准、部署与续训能力 |

资产显式导出并使用稳定 ID 或路径引用，不自动搜索“最新模型”，不静默覆盖已有资产。
仅记录指向易变运行目录的链接不能替代必要资产文件的保存；若存在外部依赖，必须明确声明。
数据集本体只在 `data/processed/` 保存，资产通过版本和摘要等信息引用，不重复复制。
`INDEX.md` 仅提供导航和简要用途，完整信息以各资产 manifest 为准。

上游权重初始化与恢复训练是不同操作：微调或后校准可以只加载模型状态并创建新 optimizer，
不能将其混同于 `run.ckpt_path` 的原训练恢复。
推理或后校准资产不默认具备续训能力；若声明可续训，必须保留相应状态并满足框架 checkpoint 路径契约。
`record/artifacts/` 不自动成为现有 runner 可直接续训的 checkpoint 目录。

### 9.2 运行现场与显式交付

`runs/` 继续按照现有 Runtime 规则隔离训练、搜索和实验的运行现场，
保留日志、checkpoint、中间文件、失败和未筛选结果，不搬迁历史运行或放宽路径约束。
论文数据及资产导出是阶段中的显式操作，不因运行结束或文件存在就自动视为验证通过。
资产选择遵循事先确定的验证协议，不能使用 Test 反馈筛选。

`record/draw/` 保存从固定论文数据生成的图表，关联生成配置、脚本和数据导出身份。
`record/note/` 保存研究解释、结论和限制，不替代机器可读结果或资产元数据。

Git 管理与本地保存分开：代码、配置、文档、索引、manifest 和适量汇总表可以跟踪；
训练数据、大模型和大型轨迹文件不默认提交。当前 `.gitignore` 未整体忽略 `record/`，
同时全局忽略 `*.ckpt`，实际导出前应明确文件级管理策略，不能将“已归档”误认为“已版本控制或备份”。

## 10. 文档、验证与扩展约定

具体组件形成可用实现后，在 [项目组件文档目录](docs/Component_Description/) 集中说明，
建议主题为 `soh_data.md`、`soh_models.md`、`soh_physics_training.md`、
`model_compression.md`、`lut_postcalibration.md` 和 `experiment_evaluation.md`。
这些是目标主题，不预先创建空文档或登记为已完成；实际文档有正文后再更新
[模块与组件文档索引](docs/Completed_Module.md)。

验证沿用 `src/soh_pylut/tests/`，按数据、模型、物理训练、压缩、后校准、评价和端到端路径补充。
公共契约用参数化测试覆盖，不为每个模型复制测试框架。
每种能力先验证样本、前向、梯度、序列化与小规模正式路径，再执行对应完整实验；
工程闭环通过不能代替复现效果或论文统计结论。
训练与离线评价保持一致的指标定义、单位和聚合语义，样本级与逐电池结果分别记录。

具体运行和配置契约以对应框架模块文档为准；项目工作流不复制公共运行主干。
普通业务能力通过配置和组件扩展；确需改变公共职责或接口时，
同步 [框架架构](ARCHITECTURE.md)、对应模块文档和测试，而不是在公共 runner 中添加任务专属分支。
本文只记录当前实现边界和仍有效的目标设计，不保存执行任务清单、会话历史或逐次实验日志。
文档维护规则见 [AGENTS.md](AGENTS.md)。
