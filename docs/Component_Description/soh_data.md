# SOH 数据构建与读取

## 1. 职责与边界

`SOHAdapter` 根据 `source.dataset` 选择 XJTU、HUST、MIT、TJU 中的一种数据，
只读取 `source.root`，生成一个独立数据版本。它不把四种数据合并输出，
也不创建训练循环、模型或实验矩阵。

公共构建接口与文件提交机制见 [data_build 模块文档](../Module_Description/data_build.md)。
SOH 通过现有 Adapter 接口接入，不修改公共 Builder；`dataset.yaml` 和
`statistics.yaml` 仍由 Builder 写入。构建交付是已归一化的 pair 数组；
`SOHPairDataset` 已接入通用 DataModule，见 [SOH 六模型](soh_models.md)。
基础训练使用通用 DataModule；完整轨迹评价见 [基线实验](baseline_experiment.md)，
标签预算与专用权限视图见 [后校准组件](lut_postcalibration.md)。

## 2. 源码与调用关系

| 路径                                           | 职责                                     |
| ---------------------------------------------- | ---------------------------------------- |
| `src/soh_pylut/data_build/adapters/soh.py`   | SOHAdapter 五阶段接入及四个来源适配器    |
| `src/soh_pylut/data_build/processing.py`     | 四源共用的清洗、SOH 换算和归一化         |
| `src/soh_pylut/data_build/schema.py`         | 内存中的轨迹、数据集、split 及特征顺序   |
| `src/soh_pylut/data_build/splits.py`         | 电池角色分配及按角色归类轨迹             |
| `src/soh_pylut/data_build/storage.py`        | 三个角色的七字段 NPZ 保存与读回          |
| `src/soh_pylut/data/datasets.py`             | 六核心字段与可选 battery_index 转换为样本字典，不二次处理 |
| `configs/dataset_build/XJTU.yaml`            | 当前单来源配置示例，作为配置组成员使用   |
| `src/soh_pylut/tests/test_soh_data_build.py` | 四源 fixture、清洗、划分及构建读回测试   |

调用关系为：

```text
Builder → SOHAdapter.create_dataset
  → source.dataset 对应的来源适配器
  → 每个 CSV 调用同一个 process_csv
  → create_splits → create_statistics → write_dataset → read_dataset
```

各来源递归读取 `source.root` 下的 `*.csv`，按相对路径排序。XJTU、HUST、MIT
不再解析额外批次字段，仅确定来源和额定容量；TJU 以 CSV 的直接父目录名选择容量。
XJTU 使用 2.0 Ah，HUST/MIT 使用
1.1 Ah，TJU 按 `Dataset_1_NCA_battery`、`Dataset_2_NCM_battery`、
`Dataset_3_NCM_NCA_battery` 分别使用 3.5、3.5、2.5 Ah。
这些是 PIKAN 的来源语义，不是公共 Builder 的任务分支。

## 3. 清洗与转换

输入是已经提取健康特征的 CSV，而不是原始充放电波形。程序按列名选取
`schema.py` 的 16 个 `FEATURE_COLUMNS` 及 `capacity`，忽略其他列；
缺失必需列时直接传播 pandas 异常，不执行特征提取或字段别名映射。

四源沿用 PIKAN 的基础处理顺序，但不把循环位置当成测量异常：

1. 清洗前在 capacity 前插入零基 `cycle index`，取 CSV 原始行序，
   不读取来源文件中的实际循环编号。
2. 将正负无穷替换为 NaN，删除含 NaN 的行。
3. 只对 16 个健康特征和 capacity 计算均值和样本标准差（`ddof=1`），一次删除
   任一列严格位于均值 ±3σ 之外的行。`cycle index` 不参与 3σ 判定，
   避免把合法的早期、晚期或有间隔的循环位置当成异常测量。
4. 重置表索引，但保留 cycle index 原值，因此循环坐标可以有间隔。
5. 将容量除以来自来源适配器的额定容量，得到比例单位的 SOH。
6. 对 16 个健康特征和循环坐标，在每个 CSV 清洗后的完整轨迹上做 min-max：

$$
x'=2\frac{x-x_{\min}}{x_{\max}-x_{\min}}-1
$$

计算使用 float64，最终输入和标签保存为 float32。不增加平滑、标签截断、
epsilon、常数列替代或额外 clip。零极差在当前实现中传播浮点运算错误。

归一化发生在划分之前，每个 CSV 使用自身清洗后的完整离线轨迹，而非训练电池
统计量。这不是 train-only 拟合或在线可用协议；Val/Test 也使用各自完整轨迹的极值。
最小值、最大值及逐行清洗记录只在处理时使用，当前不保存为文件。
训练读取的是已经转换的数组，不应再配置 `StandardizeFeatures` 或重新拟合归一化。

`statistics: {}` 保留公共配置入口，但当前 SOH 的 `create_statistics()` 不消费
其中的方法参数，也不拟合标准化统计量。`statistics.yaml` 实际保存：

- `schema_version: soh-build-summary-v1`、所选 `dataset`；
- `n_train_pairs`、`n_train_batteries`；
- `normalization` 摘要：`scope: per-csv`、`method: min-max`、`already_applied: true`。

该摘要没有归一化参数文件引用、特征统计量或各角色电池名单。

## 4. 配置和划分

沿用现有 `name/version/output_root/overwrite/seed/adapter/source/split/statistics`
字段。`source` 只需 `dataset` 和 `root`；`dataset` 使用精确的
`XJTU`、`HUST`、`MIT`、`TJU` 名称。

当前有 `XJTU.yaml`、`HUST.yaml` SOH 构建组配置，输入目录分别为
`data/interim/XJTU_data`、`data/interim/HUST_data`。
MIT/TJU 已有适配器，但没有同名配置组文件。切换来源需同时设置
`source.dataset/root` 和独立的数据版本，不能直接使用不存在的
`dataset_build=MIT` 或 `dataset_build=TJU` 配置。
相对 `source.root` 由当前工作目录解释，Builder 不会根据其 `root` 参数重定位输入目录；
CLI 从仓库根目录执行，跨目录 Python 调用应明确输入路径。

`split.train/val/test` 表示**电池数量**的三段相对比例；比例按总和归一化使用。
三个角色按 `battery_id` 隔离，而不是对拼接后的 pair 做随机切分：

1. 对来源限定的唯一 battery_id 排序，以配置 seed 随机选取 Train 电池，
   `train_size=t/(t+v+s)`。
2. 对剩余电池使用同一 seed 随机划分 Val/Test，`test_size=s/(v+s)`。
3. 每块电池继承唯一角色；按文件顺序将属于该角色的轨迹归入对应的 `SOHSplit.batteries`。
   同一 battery_id 即使对应多条轨迹，这些轨迹也只进入同一角色。
4. 写入时按角色分别构造各自轨迹的相邻 pair 并直接落盘，训练读取时不重新划分。

当前比例需要分配出三个非空电池组；电池数量不足时传播 sklearn 的异常，
不自动退回有泄漏风险的 pair 级划分。整数分配遵循 sklearn：训练电池数向下
取整，再将剩余池中的测试电池数向上取整，余下为验证电池。
各电池轨迹长度不同，所以最终 pair 数量比例不一定与配置比例相同。

这是为跨电池评估有意采用的设计，不再复刻 PIKAN Condition 1 或其主脚本中的
固定测试电池名单。仍使用配置比例和 seed，不增加新的输入配置字段。
CSV 按相对路径排序，角色内部 pair 保持文件及循环顺序。
清洗后相邻记录的原始行序间隔可以大于 1；可由 `cycle_index2-cycle_index1` 得到，
不保证是实际测试设备的循环间隔。

当前 `battery_id` 为 `<来源>:<相对 CSV 路径去后缀>`，每个 CSV 作为一条轨迹。
它不做物理电池身份去重；同一物理电池若以不同路径拆分为多个 CSV，
不会自动合并到同组。`dataset_name`、`batteries`、`battery_ids`、比例和 seed 在 `SOHSplit`
中保留到写入阶段，但不会随 NPZ 单独保存。

根目录执行：

```bash
uv run dlbuild-data dataset_build=XJTU --validate-only
uv run dlbuild-data dataset_build=XJTU
```

第一条只组合并输出配置，不读取 CSV 或检查构建结果。
`XJTU.yaml` 是组配置，不应直接当作 `--config-name` 主配置。
`output_root` 仍须满足公共 Builder 的 `data/processed/<version>` 约束。
版本名称只用于目录身份，不决定来源。
切换来源时应使用独立的 version/output_root；不会自动在输出目录下追加来源层级。
`overwrite: false` 会拒绝覆盖已经存在的版本。
构建其他版本可覆盖 `dataset_build.version`，`output_root` 的插值随之更新。
修改代码不会自动迁移或改写已有产物，旧数据版本的实际协议应以其保存内容为准。

## 5. 输出与读取

```text
<output_root>/
├── dataset.yaml
├── statistics.yaml
├── train/train.npz
├── val/val.npz
└── test/test.npz
```

每条内存轨迹 `BatteryData` 包含 `battery_id`、`x[T,17]`、`y[T,1]` 和
`cycle_index[T]`；它不是单独落盘的轨迹文件。各 split NPZ 提供以下七个数组，
其中 `P` 为该角色的 pair 数量：

| 字段                               | 形状       | dtype / 含义                    |
| ---------------------------------- | ---------- | ------------------------------- |
| `x1`、`x2`                     | `[P,17]` | float32，当前/下一条保留记录    |
| `y1`、`y2`                     | `[P,1]`  | float32，SOH 比例值             |
| `cycle_index1`、`cycle_index2` | `[P]`    | int64，归一化前的行序坐标       |
| `battery_index`                  | `[P]`    | int64，所属电池轨迹在当前角色内的编号（从 `0` 开始） |

`x` 的前 16 列为健康特征，最后一列为归一化后的行序循环坐标；
`cycle_index1/2` 则保留未归一化的原始行序。
每条长度为 `T` 的轨迹贡献 `T-1` 个 pair，不在 CSV 连接处构造伪相邻样本。

`write_dataset()` 返回 `schema_version: soh-dataset-v3` 和 `split_counts`；
Builder 只将后者用于返回结果，不把这些元数据写入 `dataset.yaml`。
当前没有 `schema.yaml`、`normalization.yaml`、`source_manifest.yaml`、
`cleaning_report.csv`、`batteries.csv`、`samples.csv`、`pairs.csv`、`arrays/`
或 NPZ `pair_index` 字段。

`dataset.yaml` 记录完整构建配置及三个 NPZ、`statistics.yaml` 的内容摘要，
不记录原始 CSV 摘要、角色电池名单或逐轨迹归一化极值。
各 split NPZ 中的 `battery_index` 可无歧义地在当前角色内切分出单条电池轨迹，但不额外落盘电池名字符串或对新输入复用同一套 min-max 参数。

最小读取示例：

```python
from pathlib import Path

import torch
from torch.utils.data import TensorDataset
from soh_pylut.data_build.adapters.soh import SOHAdapter

dataset_root = Path("data/processed/<version>")  # 替换为已构建的版本。
payload = SOHAdapter().read_dataset(dataset_root)
arrays = payload["split"]["train"]
dataset = TensorDataset(
    *(torch.from_numpy(arrays[key]) for key in ("x1", "x2", "y1", "y2"))
)
```

普通监督模型使用 x1/y1，物理模型训练使用完整 pair，六模型评价统一使用 x1/y1。
`SOHPairDataset` 已匹配这种字典数组格式。

读取结果的键为 `split`、`statistics`、`manifest` 和 `dataset_root`，最后一项是
`Path`。`read_dataset()` 一次将三个角色的有标签数组读入内存，不访问来源 CSV，
也不重新计算。它没有额外执行摘要或字段/形状校验；Builder 的公共摘要核验仅发生在构建时。
当前没有 `read_battery_arrays()`，也不提供全局 Test 封存、严格无标签访问隔离或懒加载 Dataset。

零训练压缩另使用 `data_build.storage.read_soh_split(root, role, fields=None)`，
只打开明确的一个 NPZ 并物化选定字段，不读取其他角色，不重新处理或改变数据格式。
例如重要性只读取训练的 x1/x2/battery_index，冻结评价时才读取指定角色的 x1/y1。
这不改变默认 Adapter/DataModule 一次加载三角色的行为。

`TemplateDataModule` 还原该 Adapter，注入 `SOHPairDataset` 工厂并默认组批。
batch 含上述字段（`battery_index` 在输入存在时透传）及 split 内的 `sample_id`，后者不代表电池身份。
配置入口为 `configs/data/soh_hust_pairs.yaml`，并设置 `transform: null`，
避免再次归一化。

## 6. 验证与支持范围

验证位于 `src/soh_pylut/tests/test_soh_data_build.py`，覆盖：

- 四种来源独立分发及各自容量基准。
- 测量列与 capacity 的 3σ、非有限值处理、循环间隔及数值转换对照。
- 仅循环位置超过 3σ 时，合法测量记录仍被保留。
- 配置比例、seed 重现性，电池角色互斥及 pair 成员完整覆盖。
- 同一 battery_id 的多条轨迹始终同组；电池数不足时不退回 pair 切分。
- 四源 fixture 的核心数组及 battery_index 形状/dtype、公共描述文件及产物布局。
- 公共 Builder 的单来源完整构建、TensorDataset 消费和拒绝覆盖。
- 真实 XJTU 配置组的 Hydra 组合回归。

可在根目录执行：

```bash
uv run --frozen python -m pytest \
  src/soh_pylut/tests/test_soh_data_build.py \
  src/soh_pylut/tests/test_cil_compose.py -q
```

以上 SOH/synthetic 构建与 CLI 回归合计 28 项测试已通过，XJTU 的
`--validate-only` 配置组合也已通过。现有真实 XJTU 产物完成了只读的摘要核验、
Adapter 读回、按保存配置重新处理来源 CSV 的内存重现及电池/行序端点隔离核验，
以上检查不需要重写数据版本。HUST 已有版本完成六模型的单训练/验证批次
功能验证，未开展正式训练；MIT/TJU 仍只有小型 fixture 构建验证。
不据此宣称四源全量数据验证或逐电池/完整生命周期评价。
参考来源及许可证状态见 [参考索引](../../reference_code/INDEX.md)。
