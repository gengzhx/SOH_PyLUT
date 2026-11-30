# PIKAN 剪枝、LUT 采样与量化

## 1. 职责与支持边界

本组件把已训练的 PIKAN 解网络转换为活动边紧凑模型、Float LUT 及 B4/B8/B16
量化 LUT。重要性统计、采样、编码与推理沿用 PhyLUT-SOH R32 的相关语义；
当前剪枝入口已改为按单次保留率构造可达图，不再复现 R32 的固定配额嵌套面板。
`lut-kan` 仅作为边提取、采样、量化、插值小函数的组织参考。
来源版本、关键文件摘要及许可边界见 [参考索引](../../reference_code/INDEX.md)。

不采用 `lut-kan` 的分段表、逐边逐段 scale、默认取偶舍入或稠密查表布局。
不导入参考包、不复制其训练引擎，也不把历史数字当作本项目验收阈值。
本项目继续使用已有电池级划分；算法复现不意味着数据协议与历史指标复现。

`run_compress` 每次执行一个无训练转换并保存一个自包含资产；
`workflows/compression/` 展开 M/R/B 网格，并在全部资产生成后统一评价。
剪枝微调与 LUT 校准不由 Compression 调度，后校准的当前接入限制见
[后校准阶段](lut_postcalibration.md)。本阶段不包括 MCU 部署、nibble 打包、
硬件耗时/Flash/RAM 声明、多源实验矩阵或自动选取最佳 M/R/B。

## 2. 文件与调用关系

| 路径                                                    | 职责                                                   |
| ------------------------------------------------------- | ------------------------------------------------------ |
| `src/soh_pylut/compression/pruning.py`                | 双端点去重、电池等权重要性、排序与按保留率构造可达图 |
| `src/soh_pylut/modeling/layers/active_edges.py`       | 图合法性、int16 源/目标与 int32 offsets、分段归约      |
| `src/soh_pylut/modeling/compact_pikan.py`             | 仅保存活动边参数的完整 B-spline KAN                    |
| `src/soh_pylut/compression/domains.py`                | 当前训练端点的连续紧凑网络逐层域追踪                   |
| `src/soh_pylut/compression/lut_builder.py`            | 完整边函数与整域闭区间 Float32 采样                    |
| `src/soh_pylut/compression/quantization.py`           | 按目标共享 scale 的转换和 q-latent 投影                |
| `src/soh_pylut/modeling/layers/{lut,quantization}.py` | 坐标映射、读取、舍入、STE、Q15 与整数 oracle 原语      |
| `src/soh_pylut/modeling/lut_pikan.py`                 | Float/量化活动边网络、硬前向和逐层统计                 |
| `src/soh_pylut/modeling/loading.py`                   | 显式完整权重初始化，与恢复原训练及压缩资产加载分离     |
| `src/soh_pylut/compression/{artifacts,cost}.py`       | 单文件 `.pt` 压缩资产持久化/重建、张量成本口径         |
| `src/soh_pylut/evaluation/compression.py`             | 复用 SOHRegressionMetric 的样本指标及数值诊断          |
| `src/soh_pylut/runners/compress.py`                   | 读取训练快照，执行一次剪枝/采样/量化，保存最终资产；不评价 |
| `workflows/compression/run.py`                        | CLI/Python 入口，串联网格转换与统一评价 |
| `workflows/compression/stage.py`                      | 快照与阶段级续跑、加载矩阵配置调用 `run_matrix`、资产索引、评价表格 |
| `configs/compress.yaml`、`configs/compression/soh_pikan.yaml` | 一次转换的默认配置及具名配方 |
| `configs/matrix/soh_compression.yaml`                 | 压缩阶段复用的具名矩阵配置（M/R/B 网格与 `compress` 入口） |
| `configs/workflow/soh_compression.yaml`              | 阶段配置：源 checkpoint、`matrix_config`、设备及评价角色 |
| `configs/experiment/soh_compression.yaml`             | 另行声明的压缩 HPO job；目标配方尚缺，不是 workflow 的依赖 |
| `configs/model/soh_asset.yaml`                        | 通过 `asset_path` 直接重建自包含 `.pt` 压缩资产的模型配置 |
| `configs/postcalibration/single_pruned.yaml`          | 独立剪枝微调/后校准配方，通过 `dltrain` 启动           |

```text
训练 checkpoint + 该训练目录的 config.yaml
    → workflow 展开 M × R × B → 每个组合独立调用 run_compress
    → Train 重要性 / 域采集 → 按配置剪枝、采样、量化 → 每组仅保存最终资产
    → compressed_models.yaml → 从盘加载全部资产并统一评价 → summary.csv / summary.yaml
```

普通模型和物理模型的公共契约见 [六模型](soh_models.md) 与
[物理训练](soh_physics_training.md)。

`run_compress(cfg, *, context=None)` 接收已解析的单次操作配置：

| 字段 | 当前语义 |
| --- | --- |
| `source.checkpoint` | 显式指向训练 checkpoint，不是续训入口 |
| `compression.retention_percentage`（M） | 非空且小于 100 时按保留率将稠密解网络剪成 `CompactKAN`；`null` 或 100 不剪枝 |
| `compression.resolution`（R） | 非空时采样 Float LUT；`null` 跳过 |
| `compression.quantization_bit`（B） | 非空时量化为 B4/B8/B16；R 非空时量化 LUT，R 为 `null` 时对 `CompactKAN` 权重做仅量化/剪枝后量化；`null` 不量化 |
| `compression.device`、`chunk_size`、`domain` | 转换设备、统计分块大小及域留白参数 |
| `limits.train_pairs` | 限制重要性和域统计使用的 Train pair 前缀；`null` 为完整 split |

对于稠密 PIKAN，M=100 或 `null` 且 R 非空时，不计算边重要性、不删除边，
而是将稠密解网络转换为保留全部边的 `CompactKAN`，再追踪输入域并采样 LUT。
因此 M100 可作为「不剪枝、只做 LUT 转换」的对照；保留全部边不代表查表或量化后的预测与原模型完全一致。
若 R 和 B 均为 `null`，M<100 只导出剪枝模型，M=100 或 `null` 则保留稠密解网络。
旧 `compression.stage`、`source.manifest_path` 和从紧凑资产重采样的入口不再受支持；
`configs/compress.yaml`
残留的 `evaluation.*` 和 `limits.evaluation_pairs` 不由 `run_compress` 消费。

## 3. 输入、重要性与紧凑图

输入约定为 `<原训练目录>/checkpoints/<文件>.ckpt`，且同一训练目录必须有
`config.yaml`。runner 用其中的 `model` 重建模型，用 `data.dataset_root` 定位固定数据版本，
从 Lightning `state_dict` 的 `model.` 前缀严格加载权重，不恢复源 optimizer。
训练快照由 [`run_train`](../Module_Description/run_train.md) 写入；没有该快照的旧运行
不会回退到当前训练配方或自动搜索最新 checkpoint。

重要性只读取训练角色的 `x1/x2[P,17] float32` 与
`battery_index[P] int64`。身份仅在指定数据版本和 split 内有效。
每块电池内按特征精确字节合并双端点，保持首次出现顺序；先计算电池内完整
base+spline 边值绝对均值，再对电池等权平均。不按 pair 数量给长电池额外权重，
不使用标签、验证或测试输入拟合重要性。

逐层排名按分数降序、目标/源升序。`build_pruned_mask` 从输出层按保留率选取排名靠前的边，
再逐层向输入回溯，只考虑能通向已连接节点的边。每个已连接目标至少保留一条入边，
剩余配额按重要性填充；目标配额由层总边数乘保留率后舍入，并受覆盖下限和候选边数约束。
不同 M 分别构图，不保证互相嵌套或达到固定的 R32 逐层配额。
原 `build_nested_masks` 仍在包内并有测试，但不由当前 runner 调用。

规范边为 `(layer,destination,source)`。每条活动边都必须位于输入至输出的路径上。
紧凑层参数是 base `[A]`、spline `[A,8]`、scaler `[A]`；被剪边不进入参数或执行图。
节点保留原坐标，源/目标索引为 int16，目标 offsets 为 int32。
沿目标连续片段求和，避免用 CUDA 原子 scatter 改变归约语义。
稠密、紧凑和离线采样共用 `bspline_basis` 递推。

## 4. 域、采样与编码契约

### 域和 Float LUT

`trace_domains` 接收当前训练端点 `x1`，追踪连续紧凑网络每层输入，
不是追踪递归 LUT 输出。原始极值和扩展边界为 `[I] float32`，
最终 LUT 构造配置保存扩展后的边界：

$$
m_i=\max\left(0.02(h_{i,\max}-h_{i,\min}),10^{-4}\right)
$$

$$
[L_i,U_i]=[h_{i,\min}-m_i,h_{i,\max}+m_i]
$$

留白参数以配置为准。当前端点行为刻意对齐 R32 实际入口；
不静默改为其全局契约中声明的双端点。workflow 的每个组合独立调用转换，
不会跨 R/B 缓存重要性、紧凑图或输入域。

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

## 5. 运行产物与续跑

### 单次转换

转换不读取标签或 Val/Test，不评价，也不修改源训练现场。
配置使用 `source.checkpoint` 指定上游权重，`run.ckpt_path` 必须为 `null`。
默认创建新的 `runs/compression/<name>/<id>/`：

```text
config.yaml
asset.pt
compression_result.yaml
```

成功结果包含 `status`、`run_dir` 与 `asset`。进入转换主体后发生异常时，
runner 尝试写入失败或中断结果，原异常继续传播；源 checkpoint 或快照读取失败可能没有运行目录。
资产以单个 `.pt` 文件持久化，内含物理容器配置（`container_cfg`）、轻量解网络结构元信息
（`solution_meta`）和完整 `state_dict`，不再保存 `manifest.yaml`、权重 SHA-256、数值契约、成本或来源摘要。
资产文件可独立移动加载，不依赖源 checkpoint。
权重包含完整 DDMM；紧凑/LUT 资产重建时冻结 DDMM。量化权重的 `q_latent` 键
实际保存 int8/int16 hard codes，加载到 float32 参数，不保留小数 latent 或 optimizer。

### 网格与统一评价

`run_compression_workflow(cfg, *, context=None, resume_dir=None)` 读取
`workflow/soh_compression` 结构。阶段一通过 `compress.matrix_config`（默认
`matrix/soh_compression`）与 `compress.overrides` 加载 `configs/matrix/soh_compression.yaml`
定义的 M/R/B 网格，并将 `compress.source_checkpoint`、`compress.device` 注入后交给通用
`run_matrix` 执行（也可直接通过 `dlmatrix --config-name=matrix/soh_compression` 单独运行）。
`null` 位宽表示 Float，标签形如 `M25_R2_Bfloat` 或 `M25_R2_B4`。
转换分块与 `limits.train_pairs` 仍归单次配方 `configs/compress.yaml`。

```text
runs/workflows/compression/<workflow.name>/<id>/
├── config.yaml
├── matrix/                       # run_matrix 运行目录（支持逐组合断点续跑）
├── compression_runs/             # 每个组合的单次转换目录
├── compressed_models.yaml        # 全部组合完成后写入 models 列表（含 compression_type）
└── evaluation/
    ├── summary.csv               # 主 split 汇总（含 dense_pikan 对照与 148 压缩资产）
    ├── summary.yaml
    └── <split>/
        ├── summary.csv
        ├── summary.yaml
        ├── per_battery_metrics.csv
        └── compression_degradation.csv
```

默认矩阵 `configs/matrix/soh_compression.yaml` 由 4 个子网格组成，共展开 **148 个唯一压缩资产**：5 个仅剪枝（`prune_only`）、3 个仅量化（`quant_only`：`B4/B8/B16`）、35 个 Float LUT 对照（`lut_only` 7 个 + `float_lut` 28 个）以及 105 个 `M × R × B` 量化 LUT（`mrb_quant_lut`）。支持通过 `compress.trained_model_index`（读取 `pikan_seed0_checkpoint`）或 `compress.source_checkpoint` 指定源模型。

转换完毕后，评价从源训练配置定位数据版本，按 `evaluation.splits`（或单 `evaluation.split`）先评价源 `dense_pikan` 基线，再逐个加载压缩资产计算回归指标、逐电池动力学/拐点指标、表示成本（`representation_cost` / `tensor_bytes`）与相对稠密模型的 `compression_degradation.csv`。
返回值包含 `status`、`dataset`、`output_dir`、`source_checkpoint`、`compression_index`、`compressed_count`、`model_count`、`summary_csv`、`summary_yaml` 和 `evaluation`。

`--resume` 重读原目录的 `config.yaml`，不应用新配置或覆盖。存在
`compressed_models.yaml` 时直接复用索引并重做评价；索引不存在时通过 `run_matrix`
复用 `matrix/` 下的 `experiment_result.yaml` 按组合断点续跑剩余转换。续跑评价仍需原训练快照、数据版本和索引中的资产路径可用。
工作流不自动归档到 `record/`。

成本区分逻辑位宽、实际编码容器、运行时 float32 latent、域/scale、图索引、
完整 bundle 和序列化文件大小。`deployment_tensor_bytes` 只计解网络推理张量，
不是目标 MCU 实测 Flash/RAM，不能从中直接推断加速。

## 6. 最小用法

从仓库根目录执行，将示例 checkpoint 替换为已有训练运行的路径。只测试 M100 在 R2 下的四种表示：

```bash
uv run --frozen python workflows/compression/run.py \
  compress.source_checkpoint=runs/soh_pikan/TRAIN_RUN/checkpoints/best.ckpt \
  'compress.overrides=["matrix.grids=[{compression:{retention_percentage:[100.0],resolution:[2],quantization_bit:[null,4,8,16]}}]"]' \
  evaluation.max_pairs=128
```

入口支持 `--config-name`、`--resume` 和 Hydra 覆盖，不提供 `--validate-only`。
需要用原快照续跑时，执行 `uv run --frozen python workflows/compression/run.py --resume <output_dir>`。
只做单次转换，可直接调用 `run_compress` 或定义 `type: compress` 实验 job。
当前仓库的 `experiment/soh_compression` 已改指向压缩 HPO，不是该用法的可执行示例，
见 [HPO 支持边界](../Module_Description/run_hpo.md#62-压缩搜索与-trial-剪枝边界)。
独立剪枝微调使用 `dltrain --config-name=postcalibration/single_pruned model.asset_path=...`，
输入应是仅剪枝的紧凑资产，不是 Float/量化 LUT。

Python 单次转换和加载：

```python
from soh_pylut.compression.artifacts import load_model_asset
from soh_pylut.runners.compress import run_compress
from soh_pylut.utils.config import compose_config, to_plain_dict

cfg = to_plain_dict(compose_config("configs", config_name="compression/soh_pikan", overrides=[
    "source.checkpoint=runs/soh_pikan/TRAIN_RUN/checkpoints/best.ckpt",
    "compression.retention_percentage=25",
    "limits.train_pairs=1024",
]))
result = run_compress(cfg)
model = load_model_asset(result["asset"], device="cpu")
```

## 7. 已执行验证与限制

压缩组件和工作流单独运行通过 31 项 CPU 测试：

```bash
uv run --frozen pytest -q src/soh_pylut/tests/test_compression.py src/soh_pylut/tests/test_compression_workflow.py
```

覆盖：

- 电池等权、字节去重、重要性 tie-break、当前剪枝的可达性及独立的旧嵌套图算法。
- 稠密 masked oracle 与紧凑模型的预测、一二阶输入导数和实际活动参数数量。
- 域留白、常量通道、Float 闭区间节点重建、边界与梯度语义。
- B4/B8/B16 编码、共享 scale、舍入、STE、投影保留 Adam moments、B16 反例。
- hard-code 资产独立加载、DDMM 权重保持、拒绝覆盖。
- 单次转换仅打开 Train，缺失 checkpoint 报错，拒绝使用 `run.ckpt_path`，独立剪枝微调仍走 `run_train`。
- M25/R2/Float 与 B4 网格、仅读 Train/Val、汇总表和按阶段续跑。

另用 CPU fixture 跑完默认 140 个组合的转换与统一评价。其中 M100 的 28 个组合
（7 个分辨率 × Float/B4/B8/B16）逐个重载核验，均保留该模型的全部 7596 条边，
Val 的 MAE/MAPE/MSE/RMSE 均为有限值。另经 CLI 验证 M100/R2 的四种表示均能写出 Val 汇总。
旧版 R32 固定配额对照及 GPU 结果不用于证明现行剪枝策略或工作流已验收。
正式数据上的精度、Test 性能和 MCU 部署未验证；CPU fixture 不能代替正式结果。
- 已通过绝对包路径导入重构（`workflows._common`、`workflows.compression.*`），同一 Python 进程可同时导入和运行多个 workflow 而不产生模块名冲突；148 组矩阵展开与四类子网格端到端工作流已在 CPU fixture 测试中验证。
