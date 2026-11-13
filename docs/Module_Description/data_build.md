# data_build：数据集构建与读取

## 1. 职责

源码位于 `src/soh_pylut/data_build/`：

- `builder.py`：编排构建流程、写公共描述文件、提交输出目录。
- `adapters/base.py`：定义 Adapter 接口。
- `adapters/synthetic.py`：实现 synthetic 数据的生成、划分、统计、保存与读取。
- `adapters/soh.py`、`soh/`：按 `source.dataset` 构建一种 SOH 数据来源，
  具体配置、PIKAN 处理语义及 NPZ 格式见 [SOH 数据组件](../Component_Description/soh_data.md)。

Builder 不解释具体数据内容，数据处理算法和存储格式由 Adapter 拥有。

## 2. 输出结构

当前 SyntheticAdapter 实际使用 `.npy`：

```text
data/processed/<version>/
├── train/
│   └── train.npy
├── val/
│   └── val.npy
├── test/
│   └── test.npy
├── statistics.yaml
└── dataset.yaml
```

其他 Adapter 可以选择不同文件格式，但写入与读取必须一致。

### 2.1 Synthetic 数组布局

每个 `.npy` 文件保存一个二维数组，各行格式为：

```text
[sample_id, feature_1, ..., feature_n, target]
```

数组形状为 `(当前 split 的样本数, n_features + 2)`，读取后可按以下方式提取：

| 内容 | 索引 | 形状 |
| --- | --- | --- |
| 样本编号 | `table[:, 0]` | `(样本数,)` |
| 特征 | `table[:, 1:-1]` | `(样本数, n_features)` |
| 标签 | `table[:, -1:]` | `(样本数, 1)` |

`sample_id` 是划分前生成的样本编号。采用 `-1:` 提取标签可以保留单输出维度，避免无意改变与模型预测的形状约定。

当前 `np.column_stack` 将整数编号与浮点特征、标签合并为统一的 `float64` 数组；虽然特征和标签生成时曾转换为 `float32`，落盘数组并不是 `float32`。
数据文件保存未标准化的特征，统计量仅对训练集的特征列计算，不包含样本编号或标签。后续 Dataset、Transform 应显式处理所需 dtype 和变换。

以上布局属于 SyntheticAdapter 的具体格式，不是所有 Adapter 必须遵循的公共数据契约。

### 2.2 统计量与描述文件

- `statistics.yaml`：保存 Adapter 返回的统计字典。Synthetic 保存训练集拟合统计；
  SOH 仅保存训练电池/pair 数量与 per-CSV 已归一化摘要，没有极值或归一化参数文件引用。
- `dataset.yaml`：保存此次构建配置和文件摘要。

当前 `dataset.yaml` 的结构：

```yaml
build_config:
  # 此次完整的数据构建配置
content_sha256:
  # 相对文件路径: SHA-256
```

摘要包括数据文件和 `statistics.yaml`，不包括 `dataset.yaml` 自身。
`build_config` 保存构建配置，不是自动合并旧的 `dataset.yaml`。

## 3. 构建配置

配置示例：`configs/dataset_build/synthetic.yaml`。

```yaml
name: synthetic_regression
version: synthetic_v001
output_root: data/processed/synthetic_v001
overwrite: true
seed: 42

adapter:
  _target_: soh_pylut.data_build.adapters.synthetic.SyntheticAdapter

source:
  n_samples: 128
  n_features: 8
  noise_std: 0.05

split:
  strategy: random
  ratios:
    train: 0.64
    val: 0.16
    test: 0.20

statistics:
  scope: train-only
  method: zscore
```

必填一级字段：

`name`、`version`、`output_root`、`seed`、
`adapter`、`source`、`split`、`statistics`。

`overwrite` 可选，默认 `false`；当前不接受其他一级字段。

`source`、`split`、`statistics` 的内部结构由具体 Adapter 定义。
`adapter` 使用 Hydra 实例化语法，`_target_` 指定 Adapter 类。

输出路径必须对应 `data/processed/<version>`。
目标已存在时，只有 `overwrite=true` 才允许替换。

## 4. Builder 工作流程

入口为 `run_data_build(cfg, context=None)`，接受根级操作配置或内层数据构建配置；
实际构建由 `build_dataset_version(cfg, root=None, *, allow_absolute=True)` 完成，
后者接收内层 `dataset_build` 配置。CLI 通过 RepositoryContext 传入仓库路径与路径策略。

```text
实例化 Adapter
  → create_dataset
  → create_splits
  → create_statistics（只传 train）
  → write_dataset（写临时目录）
  → 写 statistics.yaml
  → 计算文件摘要并写 dataset.yaml
  → read_dataset 读回
  → 核对公共文件与摘要
  → 提交到最终输出目录
```

`read_dataset()` 必须在数据文件和两个 YAML 文件写完之后调用。

构建先在临时目录完成，成功后再提交。
覆盖已有目录时先将旧目录临时移为备份，提交失败则尝试恢复，提交成功后删除该备份。
临时备份不是历史版本保留机制；需要保留旧数据时，应使用不同的 version 和输出目录。

成功返回 `status`、`dataset_root`、`dataset_yaml`、`statistics_yaml` 和
`split_counts`。计数单位由 Adapter 定义：Synthetic 是样本数，SOH 是 pair 数；
没有返回该元数据的 Adapter 对应值为 `None`。

## 5. Adapter 接口

Adapter 继承 `DatasetAdapter`，实现以下方法：

| 方法                   | 输入                       | 返回                                     |
| ---------------------- | -------------------------- | ---------------------------------------- |
| `create_dataset`     | source 配置、seed          | 完整数据，表示形式不限                   |
| `create_splits`      | 完整数据、split 配置、seed | 包含且仅包含 train、val、test 的字典     |
|  `create_statistics` | 训练数据、statistics 配置  | 统计量字典                               |
| `write_dataset`      | splits、目标目录           | 含字符串 `schema_version` 的元数据字典 |
| `read_dataset`       | 已保存的数据目录           | 读取结果字典                             |

各阶段的数据表示必须相互兼容。
例如，完整数据可以是宽表、数组或字典，只要后续方法能够消费。

`write_dataset()` 负责数据文件，不负责写
`statistics.yaml` 和 `dataset.yaml`，两者由 Builder 统一管理。

当前 SyntheticAdapter 的读取结果为：

```python
{
    "split": {
        "train": ...,
        "val": ...,
        "test": ...,
    },
    "statistics": {...},
    "manifest": {...},
}
```

因此，它不只是返回 splits，还同时返回统计量和描述文件。

当前接口使用带 `self` 的实例方法，不是静态方法。
避免中间状态相互影响，可以通过显式传递数据、
不在实例中保存流水线中间结果实现。

### 5.1 与训练阶段的衔接

当前 TemplateDataModule 在 setup 中读取 `dataset.yaml`，使用 `build_config.adapter` 还原 Adapter，
再调用其 `read_dataset(dataset_root)`。使用该 DataModule 时，读取结果需要提供上述 split 和 statistics 结构。

训练阶段复用已保存的划分、统计摘要与预处理结果，不再次调用 create_dataset、create_splits 或 create_statistics。
SOH 的数组已在构建时归一化，不额外应用 synthetic 的标准化变换。
SyntheticDataset 将特征和标签转换为 float32 Tensor、样本编号转换为 int64 Tensor；
StandardizeFeatures 使用已有统计量处理特征，不重新拟合。

新 Adapter 的读写格式可以不同，但 Reader、Dataset 和 Transform 必须匹配。
当前 SOH Reader 返回字典数组，而 SyntheticDataset 需要二维宽表；
更换 `dataset_root` 不会自动切换 Dataset 或完成 SOH 训练接入。
读取校验范围以实际 Reader 实现为准，不能因为 manifest 包含摘要就认定每次读取均已验证摘要。
数据组件契约、变换流水线和组批方式见 [run_train 模块文档](run_train.md)。

## 6. 使用与当前限制

从仓库根目录执行：

```bash
uv run dlbuild-data dataset_build.overwrite=false

# 选择现有 SOH 配置组；仅输出组合结果，不构建或覆盖数据。
uv run dlbuild-data dataset_build=XJTU --validate-only
```

默认数据版本已存在时，第一条命令会拒绝覆盖；第二条不执行构建或检查目标目录。

新增数据来源时，实现新的 Adapter 并添加组件配置，不修改 Builder 主流程。
现有 `synthetic.yaml`、`XJTU.yaml` 是由 `build_dataset.yaml` 选择的配置组成员，
通过 `dataset_build=<组名>` 切换；SOH 配置及实际构建命令见
[SOH 数据组件](../Component_Description/soh_data.md)。
需要独立主配置入口时，在 `configs/dataset_build/` 下创建继承 `/build_dataset`
的具名方案，并设置对应的数据版本和输出路径，不直接改写共享默认配置。
完整示例与选择方式见 [配置开发参考](configuration.md)。

当前实现需要注意：

- SyntheticAdapter 使用 `np.save` 写 `.npy`，部分注释和格式标识仍称 NPZ。
- `write_dataset()` 返回的元数据目前没有写入 `dataset.yaml`；
  其中 `split_counts` 用于构建结果返回，返回 `schema_version` 不等于产物中保存了 schema 文件。
- SyntheticAdapter 和 SOHAdapter 的读取方法加载文件与公共 YAML，但不重新核验内容摘要，
  也没有完整字段/形状/schema 验证；不能根据注释认定已经实现这些校验。
- 只向 `create_statistics()` 传入 train 不等于所有预处理都是 train-only。
  SOH 在 `create_dataset()` 中使用每个 CSV 的完整清洗后轨迹归一化，
  `create_statistics()` 只汇总训练成员；其离线协议与 Synthetic 的训练集 zscore 不同。

构建回归验证与范围见 [SOH 数据组件的验证说明](../Component_Description/soh_data.md#6-验证与支持范围)。
