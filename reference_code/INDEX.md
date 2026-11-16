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
