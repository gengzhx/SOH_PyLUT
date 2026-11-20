# PIKAN 剪枝、LUT 采样与量化

## 1. 职责与支持边界

本组件把已训练的 PIKAN 解网络转换为活动边紧凑模型、Float LUT 及 B4/B8/B16
量化 LUT。算法、采样、编码与推理语义按 PhyLUT-SOH R32 实际执行链独立实现；
`lut-kan` 仅作为边提取、采样、量化、插值小函数的组织参考。
来源版本、关键文件摘要及许可边界见 [参考索引](../../reference_code/INDEX.md)。

不采用 `lut-kan` 的分段表、逐边逐段 scale、默认取偶舍入或稠密查表布局。
不导入参考包、不复制其训练引擎，也不把历史数字当作本项目验收阈值。
本项目继续使用已有电池级划分；算法复现不意味着数据协议与历史指标复现。

支持零训练转换、可选剪枝微调、冻结后单角色评价、自包含资产保存/重载。
不包括 LUT 后校准训练流程、MCU 部署、nibble 打包、硬件耗时/Flash/RAM 声明、
多源实验矩阵或自动选取最佳 M/R/B。STE 和投影函数为后续后校准提供基础算子，
不表示后校准阶段已经实现。

## 2. 文件与调用关系

| 路径                                                    | 职责                                                   |
| ------------------------------------------------------- | ------------------------------------------------------ |
| `src/soh_pylut/compression/pruning.py`                | 双端点去重、电池等权重要性、排序、精确配额与嵌套可达图 |
| `src/soh_pylut/modeling/layers/active_edges.py`       | 图合法性、int16 源/目标与 int32 offsets、分段归约      |
| `src/soh_pylut/modeling/compact_pikan.py`             | 仅保存活动边参数的完整 B-spline KAN                    |
| `src/soh_pylut/compression/domains.py`                | 当前训练端点的连续紧凑网络逐层域追踪                   |
| `src/soh_pylut/compression/lut_builder.py`            | 完整边函数与整域闭区间 Float32 采样                    |
| `src/soh_pylut/compression/quantization.py`           | 按目标共享 scale 的转换和 q-latent 投影                |
| `src/soh_pylut/modeling/layers/{lut,quantization}.py` | 坐标映射、读取、舍入、STE、Q15 与整数 oracle 原语      |
| `src/soh_pylut/modeling/lut_pikan.py`                 | Float/量化活动边网络、硬前向和逐层统计                 |
| `src/soh_pylut/modeling/loading.py`                   | 显式完整权重与压缩资产模型加载，与恢复原训练分离       |
| `src/soh_pylut/compression/{artifacts,cost}.py`       | 资产配置/权重/摘要与张量成本口径                       |
| `src/soh_pylut/evaluation/compression.py`             | 复用 SOHRegressionMetric 的样本指标及数值诊断          |
| `src/soh_pylut/runners/compress.py`                   | 压缩主执行器：转换、可选调用 `run_train` 微调、冻结、评价 |
| `workflows/compression/run.py`                        | 薄入口：委托包内 `run_compress` / `run_experiment`     |
| `configs/compress.yaml`                               | 压缩操作公共默认配置                                   |
| `configs/compression/soh_pikan.yaml`                  | 继承 `/compress` 的 SOH PIKAN 压缩方案与矩阵、限额     |
| `configs/experiment/soh_compression.yaml`             | 将压缩作为 `type: compress` job 接入 `dlrun` 的实验清单 |
| `configs/model/soh_asset.yaml`                        | 通过 `manifest_path` 直接重建自包含压缩资产的模型配置  |
| `configs/training/soh_pruned_pikan.yaml`              | 冻结 DDMM 的剪枝微调配方（支持 `dltrain` 独立启动）    |

```text
明确的本项目 Lightning checkpoint + 模型重建配置 + 固定数据版本
    → Train 双端点重要性 → nested/reachable 图 → 未微调紧凑资产
    → 可选 run_train 微调（M100 跳过）→ restore best → 紧凑父资产
    → Train x1 域追踪 → Float LUT → B4/B8/B16
    → 冻结全部 manifest/weights → 打开指定评价角色 → CSV/YAML
```

普通模型和物理模型的公共契约见 [六模型](soh_models.md) 与
[物理训练](soh_physics_training.md)。本组件没有修改公共 runner 的执行职责。

## 3. 输入、重要性与紧凑图

输入 checkpoint 使用本项目 Lightning 的 `state_dict` 和显式 `model.` 前缀；
必须给出能重建该结构的训练配置，不推断模型或自动搜索最新文件。
权重严格加载，不恢复源 optimizer。
checkpoint 没有保存原训练配置时，重建配置仅证明结构匹配，不能证明原 seed、
损失系数或数据版本。本组件将该限制写入 provenance。

重要性只读取训练角色的 `x1/x2[P,17] float32` 与
`battery_index[P] int64`。身份仅在指定数据版本和 split 内有效。
每块电池内按特征精确字节合并双端点，保持首次出现顺序；先计算电池内完整
base+spline 边值绝对均值，再对电池等权平均。不按 pair 数量给长电池额外权重，
不使用标签、验证或测试输入拟合重要性。

逐层排名按分数降序、目标/源升序。配额阶梯由配置拥有；
即使本次只导出 M25，也先用完整阶梯构造嵌套关系，不能把独立 top-k 当作同一图。
输出层先保留重要边，前一层连接选定输出源节点的所有入边；
更早层按参考顺序补齐节点覆盖后按排名填满配额。

规范边为 `(layer,destination,source)`。每条活动边都必须位于输入至输出的路径上。
紧凑层参数是 base `[A]`、spline `[A,8]`、scaler `[A]`；被剪边不进入参数或执行图。
节点保留原坐标，源/目标索引为 int16，目标 offsets 为 int32。
沿目标连续片段求和，避免用 CUDA 原子 scatter 改变归约语义。
稠密、紧凑和离线采样共用 `bspline_basis` 递推。

## 4. 域、采样与编码契约

### 域和 Float LUT

`trace_domains` 接收当前训练端点 `x1`，追踪连续紧凑父模型每层输入，
不是追踪递归 LUT 输出。原始极值和扩展边界均保存为 `[I] float32`：

$$
m_i=\max\left(0.02(h_{i,\max}-h_{i,\min}),10^{-4}\right)
$$

$$
[L_i,U_i]=[h_{i,\min}-m_i,h_{i,\max}+m_i]
$$

留白参数以配置为准。当前端点行为刻意对齐 R32 实际入口；
不静默改为其全局契约中声明的双端点。每个父模型有独立域，
同一父模型的 R/位宽成员复用该域。

Float 表为 `[A,R] float32`，每个源域含左右端点等距采样 R 次，
采样完整 base+spline 函数。R 是总采样点数，不是分段数或区间数。
前向将输入 clamp 到域，定位左索引并线性插值，然后按活动图归约。
第一道输入 clamp 使用严格 STE；参考表达式还有第二道普通坐标 clamp，
其精确边界梯度遵循当前 PyTorch。当前 PyTorch 2.15 的该边界梯度为零，
因此不能跨版本保证越界输入仍保留非零斜率。

### B4/B8/B16

同一目标节点的全部入边、全部采样点共享 scale：

$$
q_{\min}=-2^{B-1},\quad q_{\max}=2^{B-1}-1
$$

$$
s_j=\max_{e\rightarrow j,r}|T_{e,r}|/q_{\max}
$$

$$
q_{e,r}=\operatorname{clip}\left(\operatorname{RoundAway}(T_{e,r}/s_j),q_{\min},q_{\max}\right)
$$

零通道的 scale 使用 `1/q_max`。`RoundAway` 的正负半整数均远离零，
不是 `round`/`np.rint` 的取偶规则。
B4/B8 实际容器是 int8，B16 是 int16，B4 不宣称具有 nibble 存储节省。

硬前向使用 Q15 权重，对每条边的编码插值并舍入，随后按目标累加，
最后乘目标 scale。q-latent、插值权重与编码舍入采用 STE；
`project_codes_` 在调用方 optimizer.step 后将 latent 限制到编码范围，
不清除 Adam moments。当前转换阶段不运行 q-latent 优化。

**B16 数值边界**：生产前向刻意保留 R32 的 float32 整数模拟。
`q0=32767,q1=32766,alpha=16385` 的插值可得到 32767，而精确整数 oracle
得到 32766。测试锁定该差异，不修改生产算法，也不把 oracle 差异填零。
独立 oracle 用 int64 中间量和 int32 范围核对，输入寻址及最终 scale 仍涉及浮点，
不是端到端全整数网络。

## 5. 微调、评价与资产

微调默认关闭，零训练输出明确标记为 `pruned_prefinetune`，不是 R32 已微调父模型。
开启时使用同一个 `run_train`，只优化解网络，冻结 DDMM 参数但不 detach 其输入图。
损失、指标和 best checkpoint 选择复用现有 Task；M100 永远不微调。
微调的 alpha/beta、预算和学习率来自具名训练配方。
`build_pruning_lr` 单独复现参考 epoch-1 学习率索引，不改变基础模型调度器。
`training/soh_pruned_pikan` 默认使用 `model/soh_asset`，通过 `model.manifest_path=<asset_manifest>` 加载已有紧凑资产，
既可由压缩 runner 自动注入并调度微调，也可通过 `dltrain --config-name=training/soh_pruned_pikan model.manifest_path=...` 单独启动。

评价默认 Val，关闭所有微调后的自动 Test。全部转换资产冻结后，才读取指定评价角色。
回归沿用 x1/y1 的比例单位及样本级聚合，另报相对父资产的预测差异、
逐层 clamp 次数/比例/最大距离、编码饱和与溢出，以及有限样本上的整数 oracle 差异。
饱和计数是各 batch 前向的表项事件累计，不是唯一表项数。
不根据这些结果自动选择 M/R/B 或重新构建候选。

零训练转换使用 `read_soh_split`，不打开未指定角色。
可选微调仍使用现有 TemplateDataModule，它会加载三个角色；
关闭 Test 计算不代表微调阶段实现了测试标签的物理访问封存。

每次运行建立新的 `runs/compression/<name>/<id>/`：

```text
config.yaml / source_config.yaml / provenance.yaml
importance.npz
parents/M*/mask.yaml / domains.yaml
parents/M*/training_config.yaml / training_result.yaml  # 仅微调成员
assets/<member>/manifest.yaml / weights.pt
frozen_models.yaml
evaluation/<member>.yaml
summary.csv / compression_result.yaml
```

资产 manifest 包含构造配置、图、域、位宽、父来源、数据/代码摘要和权重 SHA-256。
`load_model_asset` 严格核对摘要后重建，不读取上游 checkpoint；
目录可复制后独立使用，不覆盖已有资产。
研究 bundle 保存完整 DDMM，压缩资产的重建配置也保留冻结 DDMM 的语义。
manifest 的 numeric 字段声明布局、舍入、scale 粒度、Q15 和容器；
加载时拒绝与当前实现不符的数值契约，不把这些声明当作可任意更改的算法配置。
量化 weights 中的 q_latent 键实际保存 int8/int16 hard codes，加载时转换为运行时
float32 参数；不保留小数 latent 或 optimizer，不宣称支持原优化轨迹续训。
真正恢复微调应使用该次 `run_train` 的标准 Lightning checkpoint。
整个压缩 workflow 不支持 `run.ckpt_path` 恢复，始终新建现场，避免覆盖原训练记录。

成本区分逻辑位宽、实际编码容器、运行时 float32 latent、域/scale、图索引、
完整 bundle 和序列化文件大小。`deployment_tensor_bytes` 只计解网络推理张量，
不是目标 MCU 实测 Flash/RAM，不能从中直接推断加速。

## 6. 最小用法

从仓库根目录执行，显式指定用户提供的测试权重：

```bash
uv run --frozen python workflows/compression/run.py --validate-only \
  source.checkpoint=runs/soh_pikan/20261117T093040296471Z-8e445cca/checkpoints/best.ckpt
```

小规模 CPU 工程验证仍使用正式组件，通过覆盖缩减统计/评价输入和表示矩阵：

```bash
uv run --frozen python workflows/compression/run.py \
  source.checkpoint=runs/soh_pikan/20261117T093040296471Z-8e445cca/checkpoints/best.ckpt \
  'compression.retention_percentages=[25.0]' 'compression.resolutions=[16]' \
  limits.train_pairs=1024 limits.evaluation_pairs=128
```

也可通过 `dlrun --config-name=experiment/soh_compression` 作为标准实验 job 调度压缩，或通过 `dltrain --config-name=training/soh_pruned_pikan model.manifest_path=...` 单独启动剪枝微调。
`finetune.enabled=true` 开启剪枝微调，缩减训练预算使用：

```text
'finetune.overrides=["runtime=cpu","trainer.max_epochs=2","trainer.limit_train_batches=1","trainer.limit_val_batches=1","runtime.dataloader.num_workers=0"]'
```

`limits.train_pairs` 仅限制重要性和域采集，不替代 Trainer 的训练批数限制。
正式压缩结论必须使用完整统计范围及明确的微调预算，不能混合缩减统计产物。

库内基本调用：

```python
from soh_pylut.compression.artifacts import load_model_asset

model, manifest = load_model_asset("明确资产目录/manifest.yaml", device="cpu")
prediction = model({"x1": features})["y"]
```

## 7. 已执行验证与限制

自动测试为 `test_compression.py`、`test_compression_workflow.py`，覆盖：

- 电池等权及字节去重、重要性 tie-break、五档精确配额、嵌套与可达性。
- 稠密 masked oracle 与紧凑模型的预测、一二阶输入导数和实际活动参数数量。
- 域留白、常量通道、Float 闭区间节点重建、边界与梯度语义。
- B4/B8/B16 编码、共享 scale、舍入、STE、投影保留 Adam moments、B16 反例。
- hard-code 资产独立加载、冻结 DDMM、完整性核对与拒绝覆盖。
- fixture 上零训练转换不读 Test 数组、真实单优化器微调、M100 跳过及 epoch 边界恢复。

另外已对用户指定权重完成 CPU 缩减闭环、单 GPU 完整训练统计与完整验证角色评价，
并完成两轮、每轮两个训练/验证 batch 的单 GPU 冻结 DDMM 微调与再次转换；
以及与本地参考源码的只读对照：覆盖 61 块训练电池的 488 个 pair 上排名与五档 mask
一致；M25/M100、R2/R16/R128 的 Float/B4/B8/B16 域、表、scale、codes、
所测预测和输入梯度均一致。该对照在同一当前环境下进行，不承诺跨后端逐 bit 一致。

完整三 seed/五保留率/七分辨率矩阵、正式微调收敛、Test 性能和 MCU 部署未验证。
未微调剪枝精度下降如实保留；工程闭环通过不能代替精度恢复结论。
