# SOH 六模型基线与综合评价

## 1. 职责和支持边界

本组件实现 PhyLUT-SOH 实际采用的 MLP、CNN、KAN、Transformer、PINN、
PIKAN，并将其接入现有 `run_train` 和串行实验编排。参考来源、固定版本及
许可证状态见 [参考索引](../../reference_code/INDEX.md)。

已接入 HUST 数据版本、六模型前向/训练/保存/重载、样本级指标和最佳 checkpoint 评价。
默认配方现为 batch size 512、最多 200 epochs、单 GPU 的正式配方；
小规模验证通过调用时覆盖预算，不保留独立 smoke 配置。
损失系数搜索、多 seed 训练及逐电池完整轨迹/拐点评价见
[正式基线实验](baseline_experiment.md)。代码和配方可用不代表正式矩阵已经运行，
本文不覆盖压缩；剪枝、LUT 与量化已在
[模型压缩组件](model_compression.md) 实现；剪枝微调与 LUT 校准见
[后校准组件](lut_postcalibration.md)。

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
| `configs/training/soh_base.yaml`、`soh_*.yaml` | 共享正式基础配方和六个具名入口           |
| `configs/experiment/soh_baseline.yaml`     | 六个 train job 的有序清单，不含完整 workflow 设置 |
| `src/soh_pylut/evaluation/evaluator.py`          | 原 Task 与最佳 checkpoint 独立评价        |
| `workflows/baseline/{run,stage}.py`              | 搜索、分 seed 训练和最佳 checkpoint 评价编排 |

```text
已构建 HUST 版本 → TemplateDataModule → SOHPairDataset → 默认 collate
    → 字典 batch → 张量网络/PhysicsSOHModel → Task → run_train
    → best/last checkpoint、train_result.yaml

run_experiment → 六个 run_train，并保存各 job 的已解析配置和训练结果
完整 Baseline → 搜索 + 每个 seed 一次六模型实验
    → 原 Task + 最佳 checkpoint → 搜索与最终训练各一份评价 YAML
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
| `battery_index` | `[B]` | 新版本可选的 int64，split 内电池轨迹编号；逐电池评价必需 |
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

`soh_pylut.evaluation.evaluator.evaluate_checkpoint(cfg, checkpoint, stage="val", full_split=False, context=...)`
接收原训练的已解析配置和 checkpoint 路径（相对路径以仓库根目录为基准），
仅恢复 Task/model 状态，再通过 `evaluate_task` 沿用相同 Task 的 validate/test 路径重算指标。
它不恢复优化器、不训练、不写 checkpoint、不自动选择候选。
`run_train` 在训练目录保存 `config.yaml`；实验 job 另外保存自己的操作配置快照。
独立补评仍需调用方把原训练配置传给 `evaluate_checkpoint`。

默认保留原配置批数限制；正式配方本身评价完整 split，`full_split=True` 可显式解除调用方的批数限制。
返回值含数据根目录、checkpoint、stage、batch_limit 和指标。
完整 workflow 如何指定评价角色、写入两份 `summary.yaml`，见 [正式基线实验](baseline_experiment.md)。

## 6. 最小用法

从仓库根目录执行：

```bash
uv run --frozen dltrain --config-name=training/soh_mlp --validate-only
uv run --frozen dltrain --config-name=training/soh_pikan
uv run --frozen dlrun --config-name=experiment/soh_baseline --validate-only
```

前两条可替换为其余模型名称。训练入口默认使用正式预算，并关闭 post-fit Test。
物理模型的 alpha/beta 来自配置，默认值不代表已完成选参；
完整实验通过 [Baseline workflow](baseline_experiment.md) 先搜索系数，再组织独立 seed 训练和最佳 checkpoint 评价。
轻量 CPU 验证可对同一配方覆盖 `runtime=cpu trainer.max_epochs=1
trainer.limit_train_batches=1 trainer.limit_val_batches=1`，不能据此判断性能。

独立示例 `hpo/soh_mlp` 搜索峰值学习率时，下界不能低于固定 warmup 起点；
当前搜索范围已满足 `LinearLR` 的这一契约。若扩大搜索范围，必须同步定义
相容的 warmup 设置，不应靠禁用异常绕过调度器约束。

如需对既有 `dlrun` 结果单独补评，使用其中的 `jobs[].config_path` 和
`jobs[].result.best_checkpoint` 调用上面的 `evaluate_checkpoint()`；当前无独立补评命令。

## 7. 验证与限制

相关测试：

- `test_soh_baseline_models.py`：六模型配置、参数量、前向、梯度、保存/恢复、
  固定 seed 的参考观测值、KAN 一二阶导数和早停边界。
- `test_soh_physics.py`：解析输入导数、损失归约、双网络梯度、全局指标及 LR。
- `test_soh_baseline_training.py`：HUST fixture 从 CSV 构建到六模型实验，
  最佳权重全 split 评价、fixture post-fit Test、epoch 边界续训及缺失 checkpoint 错误。
- `test_baseline_workflow.py`：搜索选参、双 seed 训练、按 job 续跑及两份评价 YAML。

使用 `uv run --frozen python -m pytest -q` 运行完整测试。
实际 HUST 六模型曾完成单 GPU 小规模训练和完整验证集评价，
验证边界见 [正式基线实验](baseline_experiment.md)；未完成正式矩阵或正式性能排序。

另做本地只读参考核对：相同 seed、输入和 eval 状态下，六模型预测完全一致，
PINN/PIKAN 的 u/u_x/u_t/F/f 也一致。测试保留数值观测，不依赖参考包。
固定 seed 数值测试并不意味着跨 PyTorch、硬件和线性代数后端逐 bit 一致。

当前已验证 CPU 和单 GPU float32 的小规模路径；没有声明 CUDA 正式收敛、
多卡、混合精度或精确重放 mid-epoch 中断。学习率和两个优化器的标准 epoch 边界恢复已有测试。
默认 DataModule/Reader 仍一次加载三个有标签角色；关闭 Test 计算不等于
未读取 Test 数组或实现严格访问封存。单轮指标只证明功能，不代表模型性能。
