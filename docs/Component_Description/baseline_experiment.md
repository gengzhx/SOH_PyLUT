# 数据集通用六模型正式基线实验

## 1. 职责与边界

`workflows/baseline/run.py` 面向任意已构建 SOH 数据集（默认 HUST，可通过 `dataset` 与 `dataset_root` 切换）串联 PINN/PIKAN 损失系数搜索、六模型多 seed 独立训练，并统一评价搜索与训练产生的所有最佳 checkpoint 的性能指标与模型体积。它复用 `run_experiment → run_hpo/run_train`，不实现独立训练循环，也不使用测试结果反向选择系数或模型。

每次运行在导出评价表（`summary.yaml`、`summary.csv`、`grouped_summary.csv`、`per_battery_metrics.csv`）的同时生成 `trained_models.yaml`，自动标出 `pikan_seed0_checkpoint` 供下游压缩工作流直接引用。本流程不自动归档到 `record/`。

## 2. 入口与配置

| 路径                                        | 职责                                                  |
| ------------------------------------------- | ----------------------------------------------------- |
| `workflows/baseline/run.py`               | 命令入口、阶段串联、选参传递及结果路径汇总 |
| `workflows/baseline/stage.py`             | 加载实验清单与保存配置快照、按 seed 执行、收集最佳 checkpoint、评价及保存 YAML |
| `configs/experiment/soh_baseline.yaml`    | 纯 `dlrun` 六模型训练清单，不含 workflow 私有字段    |
| `configs/workflow/soh_baseline.yaml`      | 工作流元数据、搜索和训练清单引用、最终 seed 及评价角色 |
| `configs/experiment/soh_loss_search.yaml` | 显式声明 PINN/PIKAN 两个 `type: hpo` job 及执行顺序 |
| `configs/trainer/soh.yaml`                | 正式 epoch 预算及完整 split 的批数限制                |
| `configs/training/soh_*.yaml`             | 六模型正式训练配方，继承同一 `soh_base`             |
| `configs/hpo/soh_physics_loss.yaml`       | 共享的 7×7 权重网格与验证 MSE 目标                   |
| `configs/hpo/soh_{pinn,pikan}_loss.yaml`  | 两个物理模型的具名搜索入口                            |
| `src/soh_pylut/evaluation/evaluator.py`   | 原 Task / checkpoint 评价及双端点轨迹收集             |
| `src/soh_pylut/evaluation/trajectory.py`  | 逐电池轨迹与误差汇总                              |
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
不加载搜索权重。正式搜索配方关闭 post-fit Test，最终训练由 workflow 强制关闭；
两组最佳 checkpoint 均在全部最终训练完成后才评价。

主要配置字段：

| 字段 | 用途 |
| --- | --- |
| `workflow.name`、`workflow.output_dir` | 运行名称与运行目录根路径 |
| `dataset`、`dataset_root` | 目标数据集标识与数据版本路径；自动注入 HPO trial 与最终训练的 `data.dataset_root` |
| `search.enabled`、`search.preset_best_params` | 是否执行 HPO；关闭时可直接传入预设参数进行训练 |
| `search.config_name`、`train.config_name` | 引用两份独立实验清单，由 `prepare_baseline()` 加载并保存快照 |
| `search.overrides`、`train.overrides` | 仅覆盖各自引用的实验清单 |
| `train.seeds` | 每个 seed 执行一次完整的六模型清单，分别保存实验记录 |
| `train.training_overrides` | 仅覆盖最终训练配方；不会传给 HPO 内部训练 |
| `summary.split`、`summary.splits` | 评价角色（支持单 split 或 `[val, test]` 多 split） |

当前 YAML 中的 `workflow.export_dir` 尚未被入口消费。

搜索清单直接交给公共 runner。搜索预算由 `hpo/` 配方或搜索清单中
`experiment.jobs[].overrides` 指定；HPO 内部训练的预算、训练 seed 等由 `hpo.overrides` 指定。
最终训练按清单中的 job 名称匹配搜索结果，覆盖顺序为 job 自身 overrides、
`train.training_overrides`、匹配到的最优参数，最后设置运行名、seed、`run.ckpt_path=null`
及 `execution.post_fit_test=false`。未参加搜索的模型沿用原配方及最终训练的覆盖。

两阶段均用 `collect_models()` 返回按执行顺序排列的模型列表，记录来源、job 名称、
实际训练 seed、训练配置路径和最佳 checkpoint。HPO 每个 job 只返回最优 trial，
并额外附带供最终训练消费的 `best_params`。

## 3. 使用方式

在仓库根目录、HUST 数据版本就绪后执行：

```bash
uv run --frozen python workflows/baseline/run.py
```

上面的命令按正式预算运行。可通过 `--config-name` 选择其他 workflow 配置，
或追加 Hydra 覆盖，例如 `workflow.name=hust_baseline_val summary.split=val`。
要做轻量验证，应**分别**缩减两阶段的预算：在搜索清单的两个 HPO job 上覆盖
`hpo.n_trials` 和 `hpo.overrides`；最终训练通过 `train.seeds` 和
`train.training_overrides` 缩减规模。重写 `hpo.overrides` 时应保留搜索 seed 和关闭
post-fit Test 的设置。CPU fixture 提供了可运行示例，见第 5 节。

续跑时将 `RUN_DIR` 设为原工作流的 `output_dir`：

```bash
uv run --frozen python workflows/baseline/run.py --resume "$RUN_DIR"
```

续跑读取原目录的 `config.yaml`，不重新组合当前 workflow 配置。按实验记录跳过已成功
的 job，未成功 job 重新执行；两份评价 YAML 都会重算。未完成 job 仍从其配方加载配置，
因此续跑期间应保持关联配方与数据不变。该入口没有 `--validate-only`；
若只想组合两份默认实验清单，可用公共 CLI（不加载子 job 配方，也不开始训练）：

```bash
uv run --frozen dlrun --config-name=experiment/soh_loss_search --validate-only
uv run --frozen dlrun --config-name=experiment/soh_baseline --validate-only
```

去掉 `--validate-only` 只执行各自的清单，不会串联选参、独立多 seed 训练或评价。
单独训练一个模型可使用 `dltrain --config-name=training/soh_pikan` 等具名入口。

## 4. 输入输出及指标口径

输入为已构建 HUST 版本。当前版本额外提供 split 内 `battery_index[P]` int64，
不能将其当成跨 split 或跨数据版本稳定的原始电池 ID。
双端点回归输入和物理损失契约见 [六模型](soh_models.md) 与
[物理训练](soh_physics_training.md)；数据预处理仍是逐 CSV 全生命周期归一化，
不是在线无未来信息协议，见 [数据组件](soh_data.md)。

- 两组模型均在指定的完整 split 上评价。原 Task 的 MAE/MAPE/MSE/RMSE 与样本数仍按
  `x1/y1` 统计，键名为 `<split>/y/<metric>`；MAPE 保留比例，不隐式乘 100。
- 轨迹收集预测 pair 两端，按 `(battery_index,cycle_index)` 排序去重；
  重复端点优先采用 x1，补入每条轨迹的最后一个 x2，不混合不同电池。
- 拐点位置使用原始 CSV 行序坐标，检测器归一化为观测跨度上的 `[0,1]`。
  对真实曲线与预测曲线使用同一连续铰链拟合、平滑和 BIC 判据。

$$
E_{\mathrm{knee}}=100\frac{|\hat c_{\mathrm{knee}}-c_{\mathrm{knee}}|}{c_{\max}-c_{\min}}
$$

该定义不是“除以真实拐点循环数”的相对误差。真实拐点不可用时记为
`true_missing`、误差为空；真实存在但预测未检出时记为 `pred_missing`、误差为 100%。
每个 checkpoint 的 `knee_error_percent` 为真实拐点可评价电池的等权均值；
无可评价电池时为 `null`。不额外保存轨迹、逐电池明细、缺失计数或 CSV。

新运行按 `<workflow.output_dir>/<workflow.name>/<id>/` 创建目录，默认结构如下：

```text
config.yaml
trained_models.yaml                  # 模型索引与 pikan_seed0_checkpoint 引用
experiments/
    search/experiment_result.yaml
    final/seed_<seed>/experiment_result.yaml
evaluation/
    search/{summary.yaml,summary.csv,grouped_summary.csv,per_battery_metrics.csv}
    train/{summary.yaml,summary.csv,grouped_summary.csv,per_battery_metrics.csv}
```

每份 `summary.yaml` 是 `{模型序号: {model, seed, config, path, metrics, size}}` 的映射，整数键各自从 `1` 开始；`summary.csv` 与 `grouped_summary.csv` 分别记录单实例和跨 seed 聚合的性能指标（回归 + 拐点/动力学指标）与模型体积（`parameter_count`、`parameter_bytes`、`model_state_bytes`、`solution_state_bytes`、`checkpoint_bytes`）。

`run_baseline()` 返回 `output_dir`、`dataset`、`trained_models_index`、`pikan_seed0_checkpoint`、`search_result`、`training_results`、`evaluation_summaries` 与 `evaluation_csvs`。公共 runner 仍按各自配置保存 checkpoint、job 配置和 HPO 结果。

## 5. 验证与限制

`src/soh_pylut/tests/test_baseline_workflow.py` 覆盖配置快照、49 组不重复网格、
端点去重、拐点缺失规则及小规模 CPU 端到端路径。CPU fixture 中两个 HPO job 各运行
两个 trial，六模型各运行两个独立 seed；测试验证参数传递、不复用搜索权重、完整 split
评价、两份 YAML 的条目与指标，以及只重试失败 job 的续跑行为。

不使用真实 HUST 数据即可运行该验证：

```bash
uv run --frozen python -m pytest -q src/soh_pylut/tests/test_baseline_workflow.py
```

早期版本曾完成真实 HUST 的单 GPU 小规模训练和完整验证集评价；当前输出契约以 CPU
fixture 验证为准，未验证完整 116 次训练或真实 HUST 的测试集性能。

只支持串行执行。HPO 使用内存 Study：续跑可跳过已成功的 HPO job，但未成功的 HPO job
从头搜索，不恢复到单个 trial；最终训练的 job 重试也不等同于从 Lightning checkpoint 续训。
有 job 未成功时，工作流不会继续到评价，不伪造失败样本分数。

关闭测试计算不等于严格封存测试标签：现有 Reader 仍一次加载三个 split，
本方案保证测试不参与损失、checkpoint 选择及参数选择，但不宣称实现了物理访问隔离。
完整训练预算、CUDA 收敛和最终性能结论需要由实际正式实验独立确认。
