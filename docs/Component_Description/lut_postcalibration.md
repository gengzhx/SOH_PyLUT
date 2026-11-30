# 压缩模型后校准与阶段内性能评价

## 1. 职责与边界

Postcalibration 统一负责活动边紧凑模型和 B4/B8/B16 LUT 的训练恢复、固定标签预算、
纯 PDE 与可选 SOH 物理锚点两种零观测标签方法、
资产导出，以及冻结后的 MAE/MAPE/MSE/RMSE 和百分比拐点误差。不训练 Float 表，
不修改活动图、LUT 域、scale 或硬前向契约，不重新划分原 Train/Val/Test。

[Compression](model_compression.md) 的包内 runner 只做单次剪枝、采样和量化。
单次剪枝微调（`postcalibration/single_pruned`）与单次量化校准（`postcalibration/single_lut`）
均继承 `configs/postcalibrate.yaml` 并使用公共 `run_train`（`dltrain`），输入单文件 `.pt` 压缩资产。

**阶段编排：** 批量后校准已拆分为五个独立可运行的阶段脚本（均基于通用 `run_matrix`、自动过滤仅剪枝/仅量化与 Float LUT 而聚焦 105 量化 LUT 网格）：
1. `workflows/postcalibration/run_grid.py`：105 个量化 LUT 配置 × 3 方法（`data_only` / `data_physics` 满标签 + `physics_only` 零标签）× 3 seeds 全量后校准；
2. `workflows/postcalibration/run_battery_budget.py`：105 网格 × 训练电池块数 `[1, 2, 3, 6, null]` × `data_only`/`data_physics` × 3 seeds；
3. `workflows/postcalibration/run_label_budget.py`：固定全部训练电池，105 网格 × 监督标签比例 `[1%, 2%, 5%, 10%, 20%, 100%]` × `data_only`/`data_physics` + `0%` `physics_only` 参考 × 3 seeds；
4. `workflows/postcalibration/run_wrong_physics.py`：HUST 代表性面板（`M100_R16_B8`、`M25_R8_B4`、`M12.5_R4_B4`）× `[1, null]` 电池 × 5 组物理条件（纯数据、正常物理、同电池打乱、0.7× 与 1.3× 缩放）× 3 seeds；
5. `workflows/postcalibration/run_evaluate.py`：合并未校准参照（含 Float LUT）与各后校准阶段资产，在 `val`/`test` 上输出完整汇总与配对对比表。

参考行为与许可边界见 [参考索引](../../reference_code/INDEX.md)；不导入参考包、
复制其 epoch 引擎或把历史精度作为验收阈值。

## 2. 文件与调用关系

| 路径 | 职责 |
| --- | --- |
| `src/soh_pylut/data/views.py` | 电池数量选择、按 pair 比例嵌套抽样、物理池与早期物理锚点提取 |
| `src/soh_pylut/data/postcalibration.py` | Train/Val 统一多池 DataModule（对齐 `soh_postcalibration.yaml`）、循环取样与 worker epoch 传递 |
| `src/soh_pylut/tasks/postcalibration_task.py` | 无 mask 双端点监督/PDE/锚点/可选单调损失、自动优化与步后 `LUTKAN` 投影 |
| `src/soh_pylut/compression/artifacts.py` | 单文件 `.pt` 资产加载/保存与 `export_calibrated_asset`（加载 `best.ckpt` 并固化整数编码） |
| `src/soh_pylut/evaluation/postcalibration.py` | 统一加载单文件 `asset.pt` 计算回归、逐电池拐点、数值诊断、表示成本、配对增益与多 seed 汇总 |
| `workflows/postcalibration/common.py` | 量化 LUT 筛选、矩阵构建、`asset.pt` 导出回调、物理条件字段提取与阶段评估复用 |
| `workflows/postcalibration/run_grid.py` | 主网格：105 量化配置 × 3 方法 × 3 seeds 全量后校准与阶段统计 |
| `workflows/postcalibration/run_battery_budget.py` | 电池块数预算：105 网格 × `[1, 2, 3, 6, null]` 电池 × 2 方法 × 3 seeds |
| `workflows/postcalibration/run_label_budget.py` | 标签比例预算：105 网格 × `[0.01, 0.02, 0.05, 0.10, 0.20, 1.0]` + `0% physics_only` × 3 seeds |
| `workflows/postcalibration/run_wrong_physics.py` | 错误物理负对照：3 面板 × `[1, null]` 电池 × 5 物理条件 × 3 seeds |
| `workflows/postcalibration/run_evaluate.py` | 汇总未校准参照与多阶段校准资产，输出 Val/Test 汇总与对比表 |
| `configs/postcalibrate.yaml` | 单次后校准公共主配置（继承 `/train`） |
| `configs/data/soh_postcalibration.yaml` | `SOHCalibrationDataModule` 参数配置 |
| `configs/task/soh_postcalibration.yaml` | `SOHPostCalibrationTask` 参数与优化器调度配置 |
| `configs/postcalibration/single_{pruned,lut}.yaml` | 可通过 `dltrain` 启动的单次剪枝/量化后校准配方 |
| `configs/matrix/soh_postcalibration_{grid,battery_budget,label_budget,wrong_physics}.yaml` | 四类后校准矩阵参数网格配置 |
| `configs/workflow/soh_postcalibration_{grid,battery_budget,label_budget,wrong_physics,eval}.yaml` | 五个后校准阶段入口配置 |

```text
明确源资产 + 固定 Train/Val
    → no-calibration 引用 + 各方法 run_train
    → best checkpoint → 自包含校准资产
    → 可选：紧凑父资产重新采样/量化 → LUT 后校准
    → 冻结全部资产 → 指定 Val/Test 完整评价
```

单次训练通过 [公共训练接口](../Module_Description/run_train.md) 按 manifest 加载权重。
多资产阶段原设计由 workflow/Python 调用，不新增 `dlrun` job 类型或通用依赖图。

## 3. 方法和优化

| 方法名 | 监督池 (`data`) | 物理池 (`physics`) | 锚点池 (`anchor`) | 训练与验证目标 |
| --- | --- | --- | --- | --- |
| `data_only` | 按 `label_fraction` 抽取的 pair | 不消费 | 不消费 | 双端点 MSE |
| `data_physics` | 按 `label_fraction` 抽取的 pair | 选定训练电池全部输入 | 不消费 | 监督 + `alpha`·PDE + `beta`·单调项 |
| `physics_only` | 不消费（允许 `label_fraction=0`） | 选定训练电池全部输入 | 每电池最早 `x1` | PDE + `anchor_weight`·锚点 MSE |

DataModule 与 `task.method` 解耦，统一物化 `physics`、`anchor` 及（当 `label_fraction > 0` 或 `val` 阶段时）`data` 池，
由 `SOHPostCalibrationTask` 根据 `method` 按需取用。`physics_only` 默认包含早期物理锚点项
（将 `task.anchor_weight` 设为 `0.0` 即退化为无锚点纯 PDE）；`data_only` 与 `data_physics` 要求 `label_fraction > 0`
（否则 `batch` 缺少 `"data"` 池时会触发 `KeyError`）。

物理项复用 `physics_outputs`，冻结 DDMM 参数但保留对其输入的自动微分：

$$u=S(h,t),\qquad f=\partial_tu-\gamma\,F([h,t,u,\nabla_hu])$$
$$L_{\mathrm{PDE}}=\tfrac12\operatorname{mean}(f_1^2)+\tfrac12\operatorname{mean}(f_2^2)$$

其中 $\gamma$ 为 `task.physics_scale`（默认 `1.0`，负对照可设为 `0.7` / `1.3`）。当 `data.shuffle_physics=true` 时，
`read_calibration_view` 在 Train/Val 各自的每块电池内生成确定性重排索引并写入 `physics` 池的 `x1_target`/`x2_target`，
`calibration_physics_loss` 将目标速率替换为重排样本的冻结速率 `F(x_target).detach()`，使打乱与缩放负对照在 Train 与 Val 上同步生效。

后校准默认不启用单调项（`beta: 0.0`，需时可通过配置开启），并按方法自身验证目标 `val_objective` 选模：
`data_only` 为监督损失，`physics_only` 为 `PDE + anchor_weight·锚点 MSE`，
`data_physics` 为 `监督 + alpha·PDE`。各方法的 loss 不能跨方法直接排名。
Task 采用 Lightning 原生自动优化（通过 `trainer.gradient_clip_val` 裁剪梯度），
并在 `optimizer_step` 后对 `LUTKAN` 执行 `project_codes_` 投影；
Adam、warmup/cosine 与预算来自配方，参数实际取值以配置为准。
`build_postcalibration_lr` 复用参考 epoch-1 索引：前两轮采用 warmup 起点，
不直接套用基础训练的原生 LinearLR 时间索引。

紧凑模型只更新保留边的连续参数。量化 LUT 只更新 float32 `q_latent`：
前向仍为硬编码/STE/Q15，optimizer.step 后仅投影范围，不将 latent 强制舍入，
也不清空 Adam moments。DDMM、图、域和 scale 不更新，阶段导出前核对冻结状态。
量化研究资产保存真实 int8/int16 hard codes；小数 latent 和 optimizer 续训使用
标准 Lightning checkpoint，而不是导出的推理资产。

物理验证也计算输入导数，因此配方显式使用 `inference_mode=false`。
默认支持单 CPU/单 GPU float32，不宣称多卡、混合精度、梯度累积或 mid-epoch 精确恢复。

### 3.1 SOH 物理锚点

`physics_only` 对当前完整物理池中的每块电池，按 `cycle_index1` 选最早的 `x1`（并列时保留源池首个 pair）：

$$a_b=\underset{i:\,\mathrm{battery}(i)=b}{\arg\min}\;c_{i,1},\qquad L_{\mathrm{anchor}}=\frac{1}{|\mathcal B|}\sum_{b\in\mathcal B}\bigl(S(x_{a_b,1})-s_\star\bigr)^2$$
$$L_{\mathrm{physics\_only}}=L_{\mathrm{PDE}}+\lambda_{\mathrm{anchor}}L_{\mathrm{anchor}}$$

`task.anchor_soh` 对应比例单位的 $s_\star$，`task.anchor_weight` 对应
$\lambda_{\mathrm{anchor}}$；二者默认均为 `1.0`（设 `anchor_weight=0.0` 可关闭锚点）。
这两个配置只对 `physics_only` 生效。

- Train 在每一步对同一组全池锚点求电池等权 MSE，不在随机 minibatch 中重新挑“最早”点，
  不按轨迹长短加权，也不把锚点作为额外取样池增加优化步数。
- Val 使用完整原 Val 自身的早期锚点，与 Train 电池选择独立。每轮验证仅在 `step == 0` 计算一次全体锚点，
  与完整物理池按 pair 汇总的 PDE 相加，按 `val_objective` 选模。

这是“最早可用点接近满健康”的 **SOH 边界先验**，不是另一条 PDE，也不是测量标签。
因此只能称“零观测校准标签＋额外先验”，不能称完全没有监督信息。
清洗后起点不一定为真实寿命起点；若轨迹开始时已经老化，SOH=1 可能造成系统偏差。
目标值不根据 Train/Val/Test 标签自动拟合，是否适合实际数据需独立判断。

## 4. 数据和标签预算契约

数据来自已有 pair NPZ，要求 `battery_index`，形状及预处理见
[SOH 数据](soh_data.md)。不接受缺失电池身份时静默跳过拐点评价。

### 4.1 训练电池范围与统一多池契约

`SOHCalibrationDataModule` 参数直接对应 `configs/data/soh_postcalibration.yaml`：

| 参数 | 语义 |
| --- | --- |
| `dataset_root` | 已构建的数据版本目录（只读 `train/train.npz` 与 `val/val.npz`） |
| `train_battery_count` | 精确选择几块 Train 电池；`null` 表示使用全部 Train 电池 |
| `label_fraction` | 选定电池内按 pair 比例抽取的监督样本比例（`0.0` 时不生成 Train `data` 池） |
| `shuffle_physics` | 是否开启物理打乱负对照（默认 `false`；开启时在 Train/Val 各自同电池内重排 `x1_target`/`x2_target`） |
| `seed` | 固定电池排名、pair 抽样与 batch 采样的随机种子（配置绑定 `${run.seed}`） |
| `dataloader` | `num_workers`、`pin_memory` 及 `train`/`val` 各自 `batch_size` |

电池选择与 pair 抽样均采用基于 SHA256 哈希排名的确定性前缀，保证同一 `seed` 下不同 `train_battery_count`
与不同 `label_fraction` 构成嵌套子集。`read_calibration_view` 在构建阶段利用 `battery_index` 与 `cycle_index1` 完成筛选，最终 `pools` 仅保留模型实际消费的张量列（避免每步切片搬运无用索引）：
- `physics` 池保留选定电池的全部无标签输入对（`x1`, `x2`）；
- `anchor` 池提取选定范围内每块电池 `cycle_index1` 最早样本的输入（`x1`）；
- `data` 池按 `label_fraction` 抽取监督 pair（`x1`, `x2`, `y1`, `y2`，**不使用 `mask1`/`mask2`**）。

限制仅作用于 Train；Val 始终保留全量原 Val 电池与全量 pair。训练时以较大池长度定每轮步数，
较小池循环补齐；验证时各自独立顺序遍历，不重复统计小池样本，且 `physics_only` 验证不消费 `data` 池。
DataModule 不打开 `test` split。

## 5. 配置与最小使用

单次训练通过 `dltrain` 启动，传入源模型资产 `asset.pt`、数据版本目录及方法/预算覆盖项：

```bash
# 单次量化 LUT 后校准（data_physics，2 块电池，10% pair 标签）
uv run --frozen dltrain --config-name=postcalibration/single_lut \
  model.asset_path=runs/ASSET/asset.pt \
  data.dataset_root=data/processed/hust_battery_v001 \
  data.train_battery_count=2 data.label_fraction=0.1 \
  task.method=data_physics

# 单次量化 LUT 零标签物理锚点校准（physics_only）
uv run --frozen dltrain --config-name=postcalibration/single_lut \
  model.asset_path=runs/ASSET/asset.pt \
  data.dataset_root=data/processed/hust_battery_v001 \
  data.train_battery_count=2 data.label_fraction=0.0 \
  task.method=physics_only task.anchor_soh=1.0 task.anchor_weight=1.0

# 单次剪枝紧凑模型后校准
uv run --frozen dltrain --config-name=postcalibration/single_pruned \
  model.asset_path=runs/ASSET/asset.pt \
  data.dataset_root=data/processed/hust_battery_v001 \
  data.train_battery_count=2 data.label_fraction=0.1 \
  task.method=data_physics
```

恢复训练使用原次训练 `run.ckpt_path`（标准 Lightning checkpoint，不再额外保存或强校验 `calibration_views` 与 `calibration_objective`）。

## 6. 多资产阶段的评价与产物设计

回归复用 `SOHRegressionMetric`，按 x1/y1 统计 MAE/MAPE/MSE/RMSE/count。
SOH 为比例，MAPE 为比例，不隐式乘 100。轨迹按电池/循环去重，优先 x1 并补末端 x2；
百分比拐点误差沿用 [基线协议](baseline_experiment.md)：

$$E_{\mathrm{knee}}=100|\hat c_{\mathrm{knee}}-c_{\mathrm{knee}}|/(c_{\max}-c_{\min})$$

真实拐点缺失为空，预测缺失罚 100%；可评价电池按真实曲线决定，电池等权，
再对配置的校准 seed 报均值、样本标准差和有效数。单 seed 标准差为空，不填零。
当前 seed 统计表示对每个明确上游资产的校准随机性，不冒充基础预训练的独立 seed 统计。
配对变化为“校准后减未校准”，越低越好的误差指标负值表示改善。

```text
runs/workflows/postcalibration/<workflow.name>/<id>/
├── config.yaml
├── matrix/                       # run_matrix 运行目录（按 job 断点续跑）
│   └── jobs/<idx>/asset.pt       # 固化的单文件校准后模型资产
├── calibrated_models.yaml        # 本阶段校准资产索引（供 run_evaluate.py 消费）
└── evaluation/<val|test>/
    ├── runs.csv                  # 每个模型/seed 的回归、拐点、诊断、成本与路径
    ├── comparisons.csv           # 同 source_tag 校准后减未校准的配对增益
    ├── per_battery_metrics.csv   # 逐电池回归误差与拐点误差
    ├── summary.csv               # 按实验组聚合多 seed 均值、标准差与有效数
    └── summary.yaml
```

公共训练目录另外保存 best/last checkpoint 与 train_result（单次训练不再额外落盘 `data_views/views.yaml`）。
阶段指标还记录实际训练电池数量/编号、选择 seed、物理池范围、两池电池数、
实际标签数、更新数、完成 epoch、训练耗时、参数数/表项数和部署张量成本；
成本不是 MCU 实测 Flash/RAM/耗时。未请求评价时明确标记 `evaluation_status=not_requested`。
锚点资产另记录目标、权重、策略与先验来源；评价 `runs.csv`/`summary.yaml` 记录
`anchor_soh`、`anchor_weight`、Train/Val 锚点数量，`summary.csv` 保留目标与权重。
没有锚点的方法对应目标/权重为空、锚点数量为零，不将先验计入观测标签预算。
不自动归档到 record，也不自动重训六个基础模型。

## 7. 验证与限制

- **已验证**：
  - 压缩测试套件 `test_compression.py`、`test_compression_workflow.py`、`test_matrix_runner.py` 与后校准三步端到端测试 `test_postcalibration.py` 全部通过。
  - 端到端覆盖：`matrix/soh_postcalibration_grid`（9 组合）、`battery_budget`（30 组合）、`label_budget`（39 组合）与 `wrong_physics`（30 组合）配置展开；在合成数据集上完成 `run_grid.py`（自动过滤 Float LUT 与非 LUT 资产、断点续跑、`val` 统计）、`run_battery_budget.py`、`run_label_budget.py`、`run_wrong_physics.py`（`physics_condition` 无碰撞分组与 `physics_advantage.csv`）、`export_calibrated_asset`（DDMM 冻结核验）与 `run_evaluate.py`（在 `val`/`test` 产出完整汇总表）。
- **已知限制**：
  - 真实 HUST 正式预算下的完整训练、多 seed 精度恢复、硬件部署及统计显著性均未在本轮验证。
