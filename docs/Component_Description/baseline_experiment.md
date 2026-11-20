# HUST 六模型正式基线实验

## 1. 职责与边界

`workflows/baseline/run.py` 负责 PINN/PIKAN 损失系数搜索、六模型多 seed 独立训练、
候选冻结和离线统一评价。它复用 `run_experiment → run_hpo/run_train`，不实现
独立训练循环，不在公共 runner 中加入 SOH 分支，不使用测试结果反向选择系数。

正式矩阵的实现与小规模路径验证不等于 116 次正式训练已经完成，更不预设
PIKAN 具有最优预测精度或拐点误差。最终结论以冻结对象的实际评价为准。

## 2. 入口与配置

| 路径                                        | 职责                                                  |
| ------------------------------------------- | ----------------------------------------------------- |
| `workflows/baseline/run.py`               | 阶段编排、预算展开、配置/代码来源记录、冻结清单       |
| `workflows/baseline/report.py`            | 冻结候选对比、baseline 胜出判定与 CSV/YAML 导出       |
| `workflows/baseline/summarize.py`         | 从实验结果重算 best checkpoint 综合指标               |
| `configs/experiment/soh_baseline.yaml`    | 纯 `dlrun` 六模型训练清单，不含 workflow 私有字段    |
| `configs/workflow/soh_baseline.yaml`      | 继承六模型清单并声明最终 seed、搜索 seed、搜索入口、评价角色 |
| `configs/experiment/soh_loss_search.yaml` | 显式声明 PINN/PIKAN 两个 `type: hpo` job 及执行顺序 |
| `configs/trainer/soh.yaml`                | 正式 epoch 预算及完整 split 的批数限制                |
| `configs/training/soh_*.yaml`             | 六模型正式训练配方，继承同一 `soh_base`             |
| `configs/hpo/soh_physics_loss.yaml`       | 共享的 7×7 权重网格与验证 MSE 目标                   |
| `configs/hpo/soh_{pinn,pikan}_loss.yaml`  | 两个物理模型的具名搜索入口                            |
| `src/soh_pylut/evaluation/evaluator.py`   | 原 Task / checkpoint 评价及双端点轨迹收集             |
| `src/soh_pylut/evaluation/trajectory.py`  | 逐电池指标汇总与跨 seed 通用统计聚合                  |
| `src/soh_pylut/evaluation/knee.py`        | 连续铰链拟合的拐点检测与百分比误差                    |

参数取值以配置为准。当前正式训练使用 HUST 固定数据版本、batch size 512、
最多 200 epochs 和单 GPU float32，保留原有验证 MSE 早停及 warmup/cosine 调度。
普通模型与物理模型的早停 patience 分别保留 11 与 21。

每个物理模型搜索 49 组 `(alpha,beta)`；两个系数均从
`[0.001,0.01,0.1,1,10,100,1000]` 中选择。GridSampler 的顺序由采样 seed 固定，
不会重复随机抽样替代完整网格；本方案不启用 pruning。
主 checkpoint 和 HPO 均按验证 MSE 最小化，分数相同时保留先完成的最优 trial。

搜索训练 seed 为 42，最终六模型各使用 `[0,1,2]`，因此共有 98 次搜索训练及
18 次独立训练。最终训练只继承所选 alpha/beta，重新初始化模型及优化器，
不将搜索权重当成最终 seed 样本。训练和搜索始终关闭 post-fit Test，
全部最终模型冻结后才执行指定角色的统一评价。

`baseline.search_config` 引用 `experiment/soh_loss_search`，搜索 job 的名称必须
与最终训练清单中的模型名称对应，以便传递各自最优系数。HPO job 的名称、类型、
配置入口、顺序和实验异常策略直接由该 YAML 声明，workflow 不再动态构造 job。
workflow 只叠加本次运行的覆盖参数，保持普通 `run_experiment` 接口不变。
覆盖顺序为 job 自身 overrides、`baseline.hpo_overrides`；内部训练的固定覆盖
之后再叠加 `baseline.training_overrides`，最后固定搜索 seed、独立初始化与关闭 Test。

现有 SOH smoke 配置已替换为正式配置；轻量验证通过同一入口的覆盖参数表达，
不另行维护简化模型、简化 loss 或另一套训练配方。

## 3. 使用方式

在仓库根目录检查整个矩阵的配置组合和训练次数，不开始训练：

```bash
uv run --frozen python workflows/baseline/run.py --validate-only
```

GPU 小规模验证：六模型单 seed、每个物理模型两个 trial、两轮各两个训练/验证批次；
仍使用 batch size 512，最终离线评价使用完整验证集，不执行测试评价：

```bash
uv run --frozen python workflows/baseline/run.py \
  experiment.name=hust_baseline_gpu_validation \
  'baseline.seeds=[0]' \
  'baseline.hpo_overrides=["hpo.n_trials=2"]' \
  'baseline.training_overrides=["trainer.max_epochs=2","trainer.limit_train_batches=2","trainer.limit_val_batches=2","runtime.dataloader.num_workers=0"]' \
  baseline.evaluation_stage=val
```

两轮验证会相应缩短 scheduler 预算，仅证明 GPU/自动微分/保存恢复/导出路径可用，
不能作为收敛或正式性能排序的证据。

正式全量实验（计算预算经确认后另行启动）：

```bash
uv run --frozen python workflows/baseline/run.py
```

`dlrun --config-name=experiment/soh_baseline` 只执行纯实验 YAML 中的六个单 seed 训练 job，
不执行 workflow 入口（`configs/workflow/soh_baseline.yaml`）的搜索、seed 展开、参数传递或冻结评价，不能代替上述完整命令。
单独训练仍可使用 `dltrain --config-name=training/soh_<model>`。

搜索实验本身可以直接交给公共 CLI：

```bash
uv run --frozen dlrun --config-name=experiment/soh_loss_search --validate-only
```

去掉 `--validate-only` 将按该配置执行两项完整 HPO，不执行后续独立 seed 训练
或冻结评价，也不自动使用外层 workflow 的预算覆盖。完整基线实验仍使用 `run.py`。

## 4. 输入输出及指标口径

输入为已构建 HUST 版本。当前版本额外提供 split 内 `battery_index[P]` int64，
不能将其当成跨 split 或跨数据版本稳定的原始电池 ID。
双端点回归输入和物理损失契约见 [六模型](soh_models.md) 与
[物理训练](soh_physics_training.md)；数据预处理仍是逐 CSV 全生命周期归一化，
不是在线无未来信息协议，见 [数据组件](soh_data.md)。

- 原 Task 的 MAE/MAPE/MSE/RMSE 仍按 `x1/y1` 样本统计，主精度指标为 RMSE。
- 轨迹收集预测 pair 两端，按 `(battery_index,cycle_index)` 排序去重；
  重复端点优先采用 x1，补入每条轨迹的最后一个 x2，不混合不同电池。
- 预测 CSV 的 `in_regression` 区分参与原回归指标的 x1 与仅补齐轨迹的末端 x2；
  不应把整个轨迹 CSV 直接当成原回归视图。
- 逐电池回归统计复用 `SOHRegressionMetric`。所有回归误差保持 SOH 比例单位，
  MAPE 为比例，不隐式乘 100。
- 拐点位置使用原始 CSV 行序坐标，检测器归一化为观测跨度上的 `[0,1]`。
  对真实曲线与预测曲线使用同一连续铰链拟合、平滑和 BIC 判据。

$$
E_{\mathrm{knee}}=100\frac{|\hat c_{\mathrm{knee}}-c_{\mathrm{knee}}|}{c_{\max}-c_{\min}}
$$

该定义不是“除以真实拐点循环数”的相对误差。真实拐点不可用时记为
`true_missing`、误差为空；真实存在但预测未检出时记为 `pred_missing`、误差为 100%。
逐 seed 拐点分数为真实拐点可评价电池的等权均值，另报可评价数和缺失数，
不因预测是否成功检出而改变评价电池集合。

模型汇总对配置指定的独立 seed 分数取均值和样本标准差（ddof=1），单 seed
标准差为空，不伪装成零方差。RMSE 与拐点误差分别排名，不构造未定义的混合分数；
存在不可评价 seed 时不以缩小样本集合产生拐点排名。并列最低者均列为 winner。
`pikan_best_both` 只描述当前配置下的观测均值排名，不表示统计显著或全局最优。

每次运行新建 `runs/baseline/<name>/<id>/`：

```text
config.yaml / plan.yaml / provenance.yaml / workflow_result.yaml
selected_params.yaml
frozen_models.yaml
experiments/...                         # 搜索和最终训练的公共实验记录
evaluation/
    predictions/<model>_seed_<seed>.csv
    per_battery_metrics.csv
    runs.csv
    summary.csv / summary.yaml
```

公共 runner 仍在原有 `runs/` 子目录保存 checkpoint 和 HPO 产物。
冻结清单绑定全部最终 checkpoint、已解析训练配置及数据清单的 SHA-256；
评价还核对所用 NPZ 与数据清单，避免冻结后悄悄换权重、配置或数据。
`provenance.yaml` 保存 Git revision、相关 Python/YAML 文件摘要、PyTorch/CUDA 构建信息；
工作树未提交的实现也有独立内容摘要，不把 Git revision 当成完整代码身份。

## 5. 验证与限制

`src/soh_pylut/tests/test_baseline_workflow.py` 覆盖声明式 HPO job 的加载、顺序与覆盖优先级、
完整预算展开、49 组不重复网格、
冻结参数传递、不复用搜索权重、端点去重与电池隔离、拐点缺失规则、排名不预设
PIKAN 领先、冻结完整性检查，以及 fixture 上的真实搜索/训练/测试/导出闭环。
自动测试缩减运行规模，但使用同一正式配置和公共 runner。

已通过 CPU fixture 上的完整编排闭环，以及真实 HUST 的单 GPU float32 小规模验证：
batch size 512、每项两轮各两个训练/验证批次、两个物理模型各两个 trial、
六模型各一个独立 seed；随后完整评价 8 块验证电池的 12,875 个 x1 样本。
该 GPU 路径包含物理输入自动微分、checkpoint 恢复、轨迹去重与拐点导出，
没有执行真实 HUST 测试集评价，也没有执行完整 116 次正式训练。

本编排只支持串行执行；现有 HPO 使用内存 Study，不提供数据库恢复，
中断或 trial 普通异常会停止当前搜索，不能假设已有 trial 会自动跳过。
异常保留原语义，阶段记录标为 failed/interrupted，不给失败样本填零分。

关闭测试计算不等于严格封存测试标签：现有 Reader 仍一次加载三个 split，
本方案保证测试不参与损失、checkpoint 选择及参数选择，但不宣称实现了物理访问隔离。
完整训练预算、CUDA 收敛和最终性能结论需要由实际正式实验独立确认。
