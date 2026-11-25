# Reference Code Index

本文件是 `reference_code/` 的唯一导航入口，用于登记本地参考实现及其适用边界。实际参考仓库只保存在本地，不纳入版本控制。

参考代码不是本项目的设计、约束、审批或状态依据。使用时必须服从已批准的 Roadmap、Stage Plan、Constraint Bundle、Task Pack、人工决定和 Gate，不得据此扩大任务范围。

## 使用流程

1. 只有当前任务确实需要借鉴已有实现时才查阅本索引。
2. 根据任务所属模块、阶段和具体用途选择一个匹配条目。
3. 只读取该条目列出的关键入口和推荐模块，不得递归扫描整个 `reference_code/`。
4. 复制或改编前核对固定版本、许可证兼容性、安全风险和本项目契约；记录必要的来源归属。
5. 新增、移除或更新本地参考仓库时，同步更新对应条目。

## 目录约定

- `external/`：外部开源或第三方参考仓库。
- `internal/`：经授权保存在本地的内部参考实现。
- `snippets/`：有明确来源、许可证和用途的最小代码片段。

## 当前条目

### `external-pikan-data` — PIKAN 数据处理参考

- 本地路径：`reference_code/external/PhyLUT-SOH/reference_code/external/PIKAN`
- 主要能力：四源特征 CSV 的共享清洗、SOH 换算、per-CSV 全轨迹 min-max 和相邻 pair 划分。
- 关键入口：`dataloader/dataloader.py`，特别是 `DF.delete_3_sigma`、`read_one_csv`、`load_one_battery` 和 `load_all_battery`。
- 来源：<https://github.com/USTC-AI4EEE/PIKAN>
- 固定版本：`1e928242fa2e9aaab346eeace0febca735850e6a`；本次数据处理入口与该 HEAD 比较仅存在 CRLF 换行差异。
- 许可证：`UNKNOWN`，未发现明确许可证文件；本项目按行为独立组织实现，不引入参考包作为运行依赖。
- 对应阶段或用途：SOH 数据集创建，按用户配置的 `source.dataset/root` 每次构建一个来源。
- 推荐参考模块：`data_build/adapters/soh.py` 与 `data_build/soh/` 的清洗、转换、容量映射和同电池相邻 pair 构造。
- 不适用范围：不复制其 GPU 数据加载、训练循环、其他归一化方法、预制 `.pt` 数据或历史实验结果；不使用各训练脚本的固定测试名单替代用户三段比例。
- 已知限制：原 loader 在当前 pandas 下存在整数列回写归一化浮点值的兼容性问题；源文件枚举顺序依赖文件系统。本项目用浮点数组承载结果，按相对路径排序，比例和 seed 来自配置。另外有意将 cycle index 排除出 3σ，并以 battery_id 隔离 Train/Val/Test，不再复刻参考的 pair 级切分或宣称历史成员逐项一致。
- 检查状态：数据行为已按本地源码核对；四源 fixture 与真实 XJTU 构建读回已验证；许可兼容性仍为 `PENDING`，日期 2026-11-12，后续分发前由用户确认。

### `external-phylut-baselines` — PhyLUT-SOH 六模型基线

- 本地路径：`reference_code/external/PhyLUT-SOH`
- 主要能力：MLP/CNN/KAN/Transformer/PINN/PIKAN 的结构、初始化、前向、pair 物理损失、优化与验证指标语义。
- 关键入口：源码为 `src/phylut_soh/` 下的 `modeling/r32_models.py`、`modeling/bspline_kan.py`、`tasks/r32_s01.py`、`experiments/r32_s01_engine.py`；配置为仓库根目录下的 `configs/global_contract/r32_reference_faithful_six_model.yaml`。
- 来源：用户提供的本地 PhyLUT-SOH 项目；外部发布 URL 为 `UNKNOWN`，其模型行为来源另包含 <https://github.com/USTC-AI4EEE/PIKAN>。
- 固定版本：`252a5751eadaf3baa0620a23d29d5417abcd57d1`，同时以下列关键文件 SHA-256 绑定本地实际内容。
- 许可证：`UNKNOWN`，未发现参考根目录明确许可证；不复制其治理/训练引擎或引入参考包依赖，按行为独立组织实现，分发许可仍待确认。
- 对应阶段或用途：HUST 六模型训练组件与 CPU 功能验证，仅样本级综合评价；不启动正式训练、搜索或逐电池评价。
- 推荐参考模块：本项目 `modeling/soh/`、`modeling/layers/bspline_kan.py`、`tasks/soh/` 及 `configs/model/soh_*.yaml`。
- 不适用范围：不迁移参考的独立 epoch 循环、Stage/Gate/FILE 编号、自动重试、历史结果、LUT、压缩、设备部署或论文数值；不替换本项目固定电池级 split。
- 已知限制：本项目的电池级划分与参考原始协议不同；输入坐标为归一化行序，非物理时间；单调项使用 sum 并依赖批大小。固定 seed 前向一致不能代替正式收敛验证。
- 检查状态：2026-11-13，Agent 已核对本地行为与关键文件摘要，并在相同 seed/输入下核对六模型 eval 预测及两物理模型的 u/u_x/u_t/F/f；均一致。CPU 功能测试通过，许可证兼容性与再分发授权仍为 `PENDING`，待用户确认。

关键源码内容摘要：

| 路径（相对 `src/phylut_soh/`） | SHA-256 |
| --- | --- |
| `modeling/r32_models.py` | `b9fa7f94f9cfd9a52616519dedf89b4d95ceb0eaa72c6385bb56cfa3638fbbb2` |
| `modeling/bspline_kan.py` | `d2453a05dfe9198cedebc2e620f6c7634f51d9e1b3492a3aa4a29e4eee8e70a4` |
| `tasks/r32_s01.py` | `60509690bf07b951941c9635fea7e34640d6e5eede963824e4210eeffe0148dd` |
| `experiments/r32_s01_engine.py` | `36cf79444c8ff1b47666e7ce0e2d0596fa55c4608a85bf552ef212742ae63d59` |

### `external-phylut-compression` — PhyLUT-SOH R32 压缩算法

- 本地路径：`reference_code/external/PhyLUT-SOH`
- 主要能力：训练电池等权 full-phi 重要性、精确配额/嵌套/可达剪枝、活动边紧凑图、
  冻结 DDMM 的微调、整域 Float LUT、按目标共享 scale 的 B4/B8/B16 硬前向与 STE。
- 关键入口：`src/phylut_soh/modeling/r32_s02.py`、
  `experiments/r32_s02_engine.py`、`lut/r32_s03.py`（后两者同在 `src/phylut_soh/`）；
  `configs/experiment/r32_s02_structured_pruned_parents.yaml`、
  `configs/numeric_contract/r32_bitwidth_clamp_ste.yaml`。
- 来源：用户提供的本地 PhyLUT-SOH 项目；外部发布 URL 为 `UNKNOWN`。
- 固定版本：`252a5751eadaf3baa0620a23d29d5417abcd57d1`，关键文件实际内容以下表 SHA-256 绑定。
- 许可证：`UNKNOWN`；按行为独立组织实现，不引入参考包运行依赖，再分发许可仍待确认。
- 对应阶段或用途：本项目的电池等权重要性、紧凑/LUT 算子及独立剪枝微调。
  当前压缩工作流按单次保留率回溯构图，不调用 R32 固定配额嵌套实现；见
  [模型压缩](../docs/Component_Description/model_compression.md)。
- 推荐参考模块：`compression/{pruning,domains,lut_builder,quantization}.py`、
  `modeling/{compact_pikan,lut_pikan}.py`、`tasks/{physics_task,schedulers}.py`。
- 不适用范围：不复制参考独立 epoch 引擎、治理/历史编号、自动恢复调度、历史实验指标、
  MCU 资源声明、测试反馈或数据划分；不把 R32 配置中的双端点域声明覆盖到实际当前端点入口。
- 已知限制：本项目数据划分、上游选参协议不同；R32 实际 LUT 域仅追踪训练当前端点；
  B16 float32 整数模拟存在与精确整数 oracle 差 1 码的边界情况；
  第二道普通坐标 clamp 的精确边界梯度依赖 PyTorch 版本。上述行为均显式保留，不静默修正。
- 检查状态：2026-11-17，针对旧版固定配额压缩链核对关键文件与只读数值结果：
  同一测试权重、覆盖 61 块电池的 488 个 pair 上排名/五档 mask 一致；
  M25/M100、R2/R16/R128、Float/B4/B8/B16 的域、表、scale、codes、
  所测预测与输入梯度一致。该结果不验证现行剪枝 runner 或工作流。
  自动测试不依赖该参考目录。许可与再分发授权仍为 `PENDING`。

关键源码摘要（路径相对于 `src/phylut_soh/`）：

| 路径 | SHA-256 |
| --- | --- |
| `modeling/r32_s02.py` | `d571e66b37fffcc9f31e392dd513333cc8df29efda1be1ceb3b4890a14a2c671` |
| `experiments/r32_s02_engine.py` | `77d87f77f7530381851c3f94b5535d3570d6e9beb6ba15a212f649ed09ca157a` |
| `lut/r32_s03.py` | `48f9f036c99a4428654f3b5309795d1bafc93cf6e7ed1dc0aec8809a706fbb97` |

### `external-phylut-postcalibration` — 剪枝与量化后校准行为参考

- 本地路径：`reference_code/external/PhyLUT-SOH`
- 主要能力：S02 冻结 DDMM 的连续剪枝微调；S04/S06 双端点监督、冻结 DDMM PDE、q-only 硬前向训练、投影、方法自身验证目标、零标签访问隔离和固定电池预算；S04 按角色物理视图选取最早当前端点的 SOH=1 锚点。
- 关键入口：`src/phylut_soh/experiments/r32_s02_engine.py`、`r32_s04.py`、`r32_s04_engine.py`、`r32_s06.py`，以及 `src/phylut_soh/contracts/r32_s04.py`；LR 复用 `experiments/r32_s01_engine.py:scheduled_lr`。
- 来源：用户提供的本地 PhyLUT-SOH 项目；外部发布 URL 为 `UNKNOWN`。
- 固定版本：`252a5751eadaf3baa0620a23d29d5417abcd57d1`，本地实际采用内容由下表 SHA-256 绑定。
- 许可证：`UNKNOWN`；独立组织行为实现，不导入参考包、不复制独立训练引擎，再分发许可仍待确认。
- 对应阶段或用途：本项目后校准 Task、数据视图、配方、校准阶段编排与 CPU fixture 工程验证。
- 推荐参考模块：`data/{views,postcalibration}.py`、`tasks/{postcalibration_task,schedulers}.py`、`runners/postcalibrate.py`。
- 不适用范围：不复制历史矩阵/固定电池数量、治理编号、独立 epoch 引擎、测试反馈、scale 联合 QAT、后来固定 Train 锚点的变体、额外负对照或历史性能数字。
- 已知限制：本项目 Train/Val 为整电池隔离，不能复用参考同一开发电池的跨角色名单；端点标签比例是本项目扩展。紧凑模型少标签/零标签也是扩展；原剪枝 loss/选模与量化校准 loss/选模分别保留，不能统一宣称完全相同算法。锚点目标与权重可配置也是扩展，默认均为 1；锚点是额外先验，不是测量标签，其有效性未由工程测试证明。
- 检查状态：2026-11-20，已核对双端点损失、PDE、锚点选取/电池等权损失/按角色验证、投影、验证目标、epoch-1 LR 和标签访问路径；工程证据见后校准组件文档，正式恢复结论与许可确认仍为 `PENDING`。

关键源码摘要（路径相对于 `src/phylut_soh/`）：

| 路径 | SHA-256 |
| --- | --- |
| `experiments/r32_s04.py` | `e91e2d616ab619474e7dd691b1dad826e875d61036d29b896b9e8ee1049931f3` |
| `experiments/r32_s04_engine.py` | `1a5a60316ce2b91e7e5762e558a0fb017bc733208981256682398382abe6a720` |
| `experiments/r32_s06.py` | `557d22ad5c3f3c20520ff4ed4a60a1ce45b9275d57d15364785eb82c7db20ef4` |
| `contracts/r32_s04.py` | `99e82ec72c5eb3e89b07b97d5be50e040ccc1b67b97334e361250fd66e578db0` |

### `external-lut-kan-primitives` — LUT-KAN 小函数组织参考

- 本地路径：`reference_code/external/PhyLUT-SOH/reference_code/external/lut-kan`
- 主要能力：边函数适配、采样网格、离线表项量化、寻址/插值/反量化的独立小函数组织。
- 关键入口：`src/quant/lut_builder.py`、`src/kernels/lut_math.py`、
  `src/kernels/lut_backend_reference.py`、`src/models/kan_wrapper.py`。
- 来源：<https://github.com/KuznetsovKarazin/lut-kan>
- 固定版本：`UNKNOWN`（本地副本无独立 Git 元数据）；采用的关键参考内容以下列 SHA-256 绑定。
- 许可证：`MIT`，已定位本地 `LICENSE`；不整体引入或复制其适配器/后端。
- 对应阶段或用途：本项目压缩原语的职责拆分，不作为 R32 数学或运行时行为的权威。
- 推荐参考模块：`compression/lut_builder.py`、
  `compression/quantization.py`、`modeling/layers/{lut,quantization}.py`。
- 不适用范围：不采用其分段表、逐边逐段量化、取偶舍入、uint8 默认值、稠密布局、
  单共享 knots 限制、忽略加载异常的兼容代码、训练脚本或部署性能结论。
- 已知限制：通用构建器的半开采样间距 `/L` 与推理的 `u*(L-1)` 坐标约定不一致，
  不作为本项目采样实现；源码和脚本中未发现完整的重要性/剪枝选择/紧凑图算法。
- 检查状态：2026-11-17，Agent 已只读检查算法、MIT 许可证和相关测试；
  核心原语采用 R32 语义独立实现，无该包运行依赖，外部版本身份仍为 `UNKNOWN`。

| 路径 | SHA-256 |
| --- | --- |
| `src/quant/lut_builder.py` | `401ff82b14e06e27324cdc3badf0a4bf0b9bd260848d7ca4e814e9acabe6bec7` |
| `src/kernels/lut_math.py` | `dbd98ff9265014def17fa367b7c5a5c2f8b1756a8c91fdb4bf1206681aec1503` |
| `src/kernels/lut_backend_reference.py` | `85996638ebe91e3d9e04533a4e90accbfe1049caccb2bf9059a5fd0cfcc1e670` |

### `external-mcu-deployment` — PhyLUT-SOH R32-S08 与开发板显示硬件参考

- 本地路径：`reference_code/external/PhyLUT-SOH`（R32-S08）、`reference_code/external/pico_1.3inch`、`reference_code/external/xiaozhi_avatar_esp32s3-main`
- 主要能力：PlatformIO 增量构建与 Wokwi 代理桥接（R32-S08）；RP2040 `TK013F0320` 1.3" ST7789 SPI1 引脚定义（`pico_1.3inch`）；`XH-S3E-AI_V1.0` ESP32-S3-N16R8 与 SSD1306 `GPIO41/42` 引脚与镜像定义（`xiaozhi_avatar_esp32s3-main`）。
- 许可证：`PhyLUT-SOH` 为 `UNKNOWN`；`xiaozhi_avatar_esp32s3-main` 与 `pico_1.3inch` 均参考引脚与初始化序列，固件驱动为本项目独立实现。
- 推荐参考模块：`src/soh_pylut/deployment/`、`workflows/deployment/`。

## 条目模板

下列字段全部必填；信息尚未确认时必须明确填写 `UNKNOWN` 或 `PENDING`，不得留空。

### `<reference-id>` — `<仓库名称>`

- 本地路径：`reference_code/<external|internal|snippets>/<directory>`
- 主要能力：`<该实现可供借鉴的能力>`
- 关键入口：`<相对于仓库根目录的文件或目录；只列任务导航所需入口>`
- 来源：`<上游仓库 URL、内部来源或片段出处>`
- 固定版本：`<tag、release、commit SHA 或内容版本>`
- 许可证：`<SPDX 标识或内部使用条款；未知时明确标为 UNKNOWN>`
- 对应阶段或用途：`<Stage ID/track（若已分配）以及具体实现用途>`
- 推荐参考模块：`<与本项目 configs/contracts/data_build/modeling/tasks/runners 等模块的对应关系>`
- 不适用范围：`<不得借鉴或超出当前批准范围的部分>`
- 已知限制：`<兼容性、质量、性能、平台、数据或安全限制>`
- 检查状态：`<许可证兼容性与安全检查的状态、日期和责任人；未检查时标为 PENDING>`
