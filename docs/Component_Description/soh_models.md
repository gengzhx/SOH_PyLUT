# SOH 六模型基线与综合评价

## 1. 职责和支持边界

本组件实现 PhyLUT-SOH 实际采用的 MLP、CNN、KAN、Transformer、PINN、
PIKAN，并将其接入现有 `run_train` 和串行实验编排。参考来源、固定版本及
许可证状态见 [参考索引](../../reference_code/INDEX.md)。

当前交付为 CPU 功能验证：HUST 已有数据版本、六模型前向/训练/保存/重载、
样本级指标和最佳 checkpoint 评价。默认只执行单轮单批次 smoke，
没有执行正式训练、超参数搜索、多 seed 性能实验或论文数值复现。
不实现逐电池评价、完整轨迹、剪枝、LUT、量化或后校准。

SOH 数据使用本项目已有的电池级划分及离线逐 CSV 归一化，不复刻参考的
pair 级划分。默认配方和原论文数字不能直接构成同协议对比。

## 2. 源码、配置与调用关系

| 路径                                               | 职责                                        |
| -------------------------------------------------- | ------------------------------------------- |
| `src/soh_pylut/data/datasets.py`                 | 已构建六字段 pair 的 Tensor Dataset         |
| `src/soh_pylut/modeling/adapters.py`             | 张量网络到字典 batch/output 的轻量适配      |
| `src/soh_pylut/modeling/{mlp,cnn,transformer,physics}.py` | Sin MLP、残差 CNN、Transformer 及双网络容器 |
| `src/soh_pylut/modeling/layers/bspline_kan.py`   | KAN 网络和完整 B-spline 边函数              |
| `configs/data/soh_hust_pairs.yaml`               | HUST 读取、无二次归一化及 DataLoader        |
| `configs/model/soh_*.yaml`                       | 六模型结构和输入输出字段                    |
| `configs/training/soh_base.yaml`、`soh_*.yaml` | 共享 smoke 基础配方和六个具名入口           |
| `configs/experiment/soh_baseline_smoke.yaml`     | 六个 train job 的有序清单                   |
| `src/soh_pylut/evaluation/baselines.py`          | 最佳 checkpoint 独立评价与实验结果汇总      |
| `workflows/baseline/summarize.py`                | 保存综合指标 CSV/YAML                       |

```text
已构建 HUST 版本 → TemplateDataModule → SOHPairDataset → 默认 collate
    → 字典 batch → 张量网络/PhysicsSOHModel → Task → run_train
    → best/last checkpoint、train_result.yaml

run_experiment → 六个 run_train，并保存各 job 的已解析配置
    → summarize.py → 原 Task + best checkpoint → 综合指标 CSV/YAML
```

训练和评价不导入 `reference_code`。公共 runner 及原数据版本
不因本组件接入而修改。物理训练细节见 [SOH 物理训练](soh_physics_training.md)；
公共生命周期见 [单次训练模块](../Module_Description/run_train.md)。

## 3. 数据与模型契约

Dataset 输入为一个 split 的六字段 NumPy 数组，输出同名 CPU Tensor；
组批后的字段如下：

| 字段               | shape      | dtype / 含义                                     |
| ------------------ | ---------- | ------------------------------------------------ |
| `x1/x2`          | `[B,17]` | float32，当前/下一保留记录，末列为归一化循环坐标 |
| `y1/y2`          | `[B,1]`  | float32，SOH 比例                                |
| `cycle_index1/2` | `[B]`    | int64，原始 CSV 行序                             |
| `sample_id`      | `[B]`    | int64，split 内 pair 索引，不是电池 ID           |

`transform: null` 不做二次归一化；`collate: null` 使用默认组批。
Dataset 支持注入可调用的样本 transform，但不自行决定变换或重拟合统计量。
原始产物和预处理限制见 [SOH 数据](soh_data.md)。

普通模型的 `BatchInputAdapter` 取 `x1`，内部网络接收 `[B,17]`，
返回 `{"y": Tensor[B,1]}`。物理模型也满足此预测接口，并额外注册
`solution_u`、`dynamical_F` 两个网络。所有验证、测试指标都使用 `x1/y1`；
这不是两个端点混合统计，也不是对全部唯一循环去重后的评价。

## 4. 网络行为

结构参数以 [模型配置](../../configs/model/) 为准，不在此维护完整参数副本。
默认结构的参数量是复现测试的验收基准：

| 模型        |  参数量 | 关键行为                                               |
| ----------- | ------: | ------------------------------------------------------ |
| MLP         |   7,781 | Sin encoder + predictor，保留 Dropout 位置和混合初始化 |
| CNN         |   8,465 | 特征轴残差 Conv1d、BatchNorm、投影 shortcut、池化      |
| KAN         |  75,960 | 五层完整 base+spline 标量边函数                        |
| Transformer |  12,801 | 每个特征一个标量 token，无位置编码，平均池化           |
| PINN        |  13,602 | MLP 解网络及 MLP 动力学网络                            |
| PIKAN       | 132,960 | KAN 解网络及 KAN 动力学网络                            |

MLP 的 encoder Linear 权重使用 Xavier normal，bias 保留默认初始化；
predictor 保留 Linear 默认初始化。PINN 解网络在构造后对所有 Linear 再做
Xavier normal 并置零 bias；动力学 MLP 不执行这个额外重置。
不将 synthetic 的 ReLU MLP 当作已复现的 SOH MLP。

KAN 层不含 bias，采用固定等距网格及 Cox–de Boor 递推，以随机小曲线和
伪逆拟合初始化 spline 系数。`edge_values(x)` 接收 `[N,I]`，返回
`[N,I,O]` 的完整边函数值，沿 I 求和与 `forward` 相同。
常规前向用矩阵乘法，不物化完整边张量。没有网格更新、剪枝 mask 或附加正则。

## 5. 指标、选模与导出

四种普通模型使用纯 MSE，不能继承 synthetic 的 MSE+L1 组合。
`SOHRegressionMetric` 在 float64 中累计误差，以样本为统计单位：

- MAE：绝对误差均值。
- MAPE：相对绝对误差均值，分母为 `max(abs(y), float64 epsilon)`。
- MSE：平方误差均值。
- RMSE：全体样本 MSE 的平方根，不是 batch RMSE 的平均。
- count：此次实际评价的标量标签数；本任务每条样本只有一个标签。

SOH、MAE、RMSE 和 MAPE 都保持比例单位；MAPE 为 `0.01` 时表示 `1%`，
不在训练或汇总时隐式乘 100。train/val/test 的 Metric 状态各自独立，
日志名称为 `<stage>/y/<metric>`。

唯一的主 ModelCheckpoint 和早停监控 `val/y/mse`。
`train_result.yaml` 的 fit 指标仍遵循框架语义，是 fit 结束快照，
不能用于推断最佳 epoch 的其他指标。

`evaluate_checkpoint(cfg, checkpoint, stage="val", full_split=False, context=...)`
接收原训练的已解析配置，在仓库 `runs/` 范围内读取 checkpoint，
仅恢复 Task/model 状态，再通过相同 Task 的 validate/test 路径重算指标。
它不恢复优化器、不训练、不写 checkpoint、不自动选择候选。
单次 CLI 训练的调用方需自行保留原配置；实验 job 已自动保存 `config.yaml`。

默认保留原 smoke 批数限制；`full_split=True` 才使用整个指定角色。
返回值含数据根目录、checkpoint、stage、batch_limit 和指标。
汇总脚本每次创建独立导出目录，生成 `summary.csv`、`summary.yaml`，
保留失败/未运行 job 的状态，不填零分，不自动计算多 seed 置信区间。

## 6. 最小用法

从仓库根目录执行：

```bash
uv run --frozen dltrain --config-name=training/soh_mlp --validate-only
uv run --frozen dltrain --config-name=training/soh_pikan
uv run --frozen dlrun --config-name=experiment/soh_baseline_smoke
```

前两条可替换为其余模型名称。所有 SOH 训练入口默认都是 smoke：
单 epoch、单训练批次、单验证批次、CPU、关闭 post-fit Test。
物理模型的 alpha/beta 来自配置，默认值只是功能验证值，没有选参结果。
不要仅修改 epoch 数就将该配方称为正式实验：batch 限制、批大小、
LR 总预算、早停、seed、数据版本和测试策略也必须一并确定。

将 `EXPERIMENT_ID` 替换为上一步返回的实验目录名：

```bash
uv run --frozen python workflows/baseline/summarize.py \
  runs/experiments/soh_baseline_smoke/EXPERIMENT_ID/experiment_result.yaml
```

默认重算验证集一个批次。`--full-split` 显式改为完整验证集；
`--stage test` 显式使用测试角色。本阶段未对真实 HUST 执行后两种扩展评价。
本例不自动查找“最新”实验，也不根据 Test 反馈选模。

## 7. 验证与限制

相关测试：

- `test_soh_baseline_models.py`：六模型配置、参数量、前向、梯度、保存/恢复、
  固定 seed 的参考观测值、KAN 一二阶导数和早停边界。
- `test_soh_physics.py`：解析输入导数、损失归约、双网络梯度、全局指标及 LR。
- `test_soh_baseline_training.py`：HUST fixture 从 CSV 构建到六模型实验，
  最佳权重全 split 评价、fixture post-fit Test、epoch 边界续训、CSV/YAML 导出。

执行 `uv run --frozen python -m pytest -q`，全套 87 项通过，其中本组件新增
44 项。实际 HUST 六模型各完成一个训练和验证批次，并完成最佳权重的 smoke
综合指标导出；未做正式训练或性能排序。

另做本地只读参考核对：相同 seed、输入和 eval 状态下，六模型预测完全一致，
PINN/PIKAN 的 u/u_x/u_t/F/f 也一致。测试保留数值观测，不依赖参考包。
固定 seed 数值测试并不意味着跨 PyTorch、硬件和线性代数后端逐 bit 一致。

当前验证范围为 CPU/float32；没有声明 CUDA、多卡、混合精度或精确重放
mid-epoch 中断。学习率和两个优化器的标准 epoch 边界恢复已有测试。
默认 DataModule/Reader 仍一次加载三个有标签角色；关闭 Test 计算不等于
未读取 Test 数组或实现严格访问封存。单轮指标只证明功能，不代表模型性能。
