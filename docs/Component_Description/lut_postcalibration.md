# 压缩模型后校准与阶段内性能评价

## 1. 职责与边界

Postcalibration 统一负责活动边紧凑模型和 B4/B8/B16 LUT 的训练恢复、固定标签预算、
纯 PDE 与可选 SOH 物理锚点两种零观测标签方法、
资产导出，以及冻结后的 MAE/MAPE/MSE/RMSE 和百分比拐点误差。不训练 Float 表，
不修改活动图、LUT 域、scale 或硬前向契约，不重新划分原 Train/Val/Test。

Compression 现在只做剪枝、采样和量化；`finetune` 配置不再有效。原剪枝微调配方
保留为 `training/soh_pruned_pikan`，与量化校准共用公共 `run_train`。
参考行为与许可边界见 [参考索引](../../reference_code/INDEX.md)；不导入参考包、
复制其 epoch 引擎或把历史精度作为验收阈值。

## 2. 文件与调用关系

| 路径 | 职责 |
| --- | --- |
| `src/soh_pylut/data/views.py` | 精确训练电池选择、电池/循环标签授权、双池范围、固定早期锚点及身份摘要 |
| `src/soh_pylut/data/postcalibration.py` | Train/Val 双池 DataModule、循环取样与 worker epoch 传递 |
| `src/soh_pylut/tasks/postcalibration_task.py` | 监督/PDE/锚点/可选单调损失、单优化器、裁剪、投影与选模 |
| `src/soh_pylut/runners/postcalibrate.py` | 多资产校准、可选级联、来源关联、冻结及统一评价 |
| `src/soh_pylut/evaluation/postcalibration.py` | 完整回归、轨迹、拐点、成本与校准前后对比 |
| `workflows/postcalibration/run.py` | 配置化阶段入口 |
| `workflows/postcalibration/prepare_views.py` | 使用正式数据视图函数预先导出预算摘要，不训练 |
| `configs/postcalibration/soh_pikan.yaml` | 继承 `postcalibrate.yaml` 的具名阶段方案 |
| `configs/postcalibration/soh_few_battery.yaml` | 1/2/3 块训练电池的严格少电池方案 |
| `configs/postcalibration/soh_physics_anchor.yaml` | 未校准、纯 PDE、PDE＋物理锚点的零标签对照方案 |
| `configs/workflow/soh_postcalibration.yaml` | 后校准阶段引用声明，当前入口尚不解析 `calibrate` 节点 |
| `configs/training/soh_{pruned_pikan,lut_postcalibration}.yaml` | 可通过 `dltrain` 独立启动的训练配方 |

```text
明确源资产 + 固定 Train/Val
    → no-calibration 引用 + 各方法 run_train
    → best checkpoint → 自包含校准资产
    → 可选：紧凑父资产重新采样/量化 → LUT 后校准
    → 冻结全部资产 → 指定 Val/Test 完整评价
```

单次训练通过 [公共训练接口](../Module_Description/run_train.md)；
跨阶段通过 manifest 衔接，不修改公共训练 runner。当前阶段由 workflow/Python
调用，不新增 `dlrun` job 类型或通用依赖图。

## 3. 方法和优化

| 方法名 | 监督池 | 物理池 | 训练目标 |
| --- | --- | --- | --- |
| `none` | 无 | 无 | 引用原始资产，不启动零 epoch 训练 |
| `data_only` | 授权标签 | 不使用 | 双端点 MSE |
| `data_physics` | 选定训练电池内的授权标签 | 选定电池，或显式使用完整 Train | 监督 + alpha·PDE + 配方指定的 beta·单调项 |
| `physics_only` | 不读取 | 选定电池，或显式使用完整 Train | PDE，不包含标签引导单调项 |
| `physics_anchor` | 不读取 | 与纯物理方法相同；从全物理池取固定锚点 | PDE + anchor_weight·锚点 MSE |

阶段为每个输入始终保留一个未校准参考。方法矩阵仅为正标签比例展开两个监督方法，
在比例列表含零时展开已请求的 `physics_only` 和 `physics_anchor`；
不为无效的 Data-only/零标签组合伪造训练。
独立 `dltrain` 的监督方法必须有正标签预算，两个零标签物理方法必须显式设置零预算。
默认方法列表保持原样，不自动加入锚点方法；通过上述具名方案或 `calibration.methods` 显式启用。

物理项复用 `physics_outputs`，冻结 DDMM 参数但保留对其输入的自动微分：

$$u=S(h,t),\qquad f=\partial_tu-F([h,t,u,\nabla_hu])$$
$$L_{\mathrm{PDE}}=\tfrac12\operatorname{mean}(f_1^2)+\tfrac12\operatorname{mean}(f_2^2)$$

原剪枝 `pruning_reference` 配方保留监督/PDE/标签差引导单调项、验证 x1 MSE、
剪枝专用 epoch-1 LR 和不裁剪梯度的行为。全标签且两池范围一致时共用 pair 顺序，尾批不补齐；
若显式使用更大的完整 Train 物理池，则采用双池循环取样，不能把物理池误截成监督池。
将少标签、纯 Physics-only 和带锚点物理方法用于紧凑模型是本项目扩展，
不宣称参考已有相同实验。

量化 `recovery` 配方不包含单调项，按方法自身验证目标选模；Data-only 为监督损失，
纯 Physics-only 为 PDE，带锚点方法为 PDE + anchor_weight·锚点 MSE，
联合方法为监督 + alpha·PDE。各方法的 loss 不能跨方法直接排名。
Adam、warmup/cosine、裁剪与预算来自配方，参数实际取值以配置为准。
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

`physics_anchor` 对齐参考 S04 的按角色物理视图锚点，不采用后来固定 Train 锚点的协议：
对当前完整授权物理池中的每块电池，按 `cycle_index1` 选最早的 `x1`；
并列时保留源池首个 pair。选择只依赖输入和身份，不依赖标签或预测值。

$$a_b=\underset{i:\,\mathrm{battery}(i)=b}{\arg\min}\;c_{i,1},\qquad L_{\mathrm{anchor}}=\frac{1}{|\mathcal B|}\sum_{b\in\mathcal B}\bigl(S(x_{a_b,1})-s_\star\bigr)^2$$
$$L_{\mathrm{physics\_anchor}}=L_{\mathrm{PDE}}+\lambda_{\mathrm{anchor}}L_{\mathrm{anchor}}$$

`task.anchor_soh` 对应比例单位的 $s_\star$，`task.anchor_weight` 对应
$\lambda_{\mathrm{anchor}}$；二者默认均为 1，复现参考的直接相加目标。
这两个配置只对 `physics_anchor` 生效；PDE 不乘 `alpha`，不包含标签引导单调项。
纯 `physics_only` 仍严格只优化 PDE，不计算或选取锚点。

- Train 在每一步对同一组全池锚点求电池等权 MSE，不在随机 minibatch 中重新挑“最早”点，
  不按轨迹长短加权，也不把锚点作为额外取样池增加优化步数。
- `physics_scope=selected` 时锚点仅来自选定训练电池；`all_train` 时来自完整 Train 物理池。
- Val 使用完整原 Val 自身的早期锚点，与 Train 电池选择独立。每轮验证计算一次全体锚点，
  与完整物理池按 pair 汇总的 PDE 相加，按 `val_objective` 选模。
- `train/anchor_loss` 和 `val_anchor_loss` 记录未乘权重的锚点 MSE；总目标另行记录。

这是“最早可用点接近满健康”的 **SOH 边界先验**，不是另一条 PDE，也不是测量标签。
因此只能称“零观测校准标签＋额外先验”，不能称完全没有监督信息。
清洗后起点不一定为真实寿命起点；若轨迹开始时已经老化，SOH=1 可能造成系统偏差。
目标值不根据 Train/Val/Test 标签自动拟合，是否适合实际数据需独立判断。

## 4. 数据和标签预算契约

数据来自已有 pair NPZ，要求 `battery_index`，形状及预处理见
[SOH 数据](soh_data.md)。不接受缺失电池身份时静默跳过拐点评价。

### 4.1 训练电池范围与物理池

电池可用范围与标签预算是两个独立维度：先从原 Train 选出可用电池，再在其内部选择标签。
不移动样本、不重划分数据、不重新拟合归一化参数。

独立训练的 `data` 配置：

| 参数 | 语义 |
| --- | --- |
| `train_battery_count` | 精确选择几块 Train 电池；null 表示不按数量限制 |
| `train_battery_indices` | 显式指定 Train split 内的 `battery_index` 列表；与 count 互斥 |
| `battery_selection_seed` | 数量模式的固定电池排名 seed，独立于标签 view_seed 和训练 run.seed |
| `physics_scope=selected` | 默认；监督池和物理池都限制在选定训练电池内 |
| `physics_scope=all_train` | 少标签对照；监督池仍受限，但物理池显式使用完整 Train |

count 与 indices 均为空时使用完整 Train，保持原有训练池行为。数量模式按固定排名取前缀，
使同一选择 seed 下的 1/2/3 块嵌套；超出可用数量、无效编号、重复编号或同时指定两种选择会报错，
不静默裁剪。indices 不是原始 CSV 电池名称，也不能跨数据版本或跨 split 使用。

严格少电池实验使用 `selected`，例如只选两块电池时，所有训练监督和 PDE batch 都来自这两块。
其中标签仍可以只开放部分循环。物理池可以包含监督池对应的输入，不要求互斥。
两个零标签物理方法也可独立限制训练电池范围，同时仍不读取标签。

限制仅作用于 Train。原 Val 不采用 Train 的电池编号或数量筛选；
原 Test 在冻结后完整评价。已有资产预训练、剪枝重要性及可选重采样域采集仍遵循上游 Compression
协议，不据此宣称整条模型生成链只访问了这几块电池。

### 4.2 标签和验证权限

- `label_unit=battery`：在当前可用电池的固定排名中取 ceil 比例前缀，对齐参考标签预算单位。
- `label_unit=cycle`：按 `(battery_index, cycle_index)` 合并双端点后取固定排名前缀。
- 固定 `view_seed` 产生嵌套预算，不用标签数值选样；Train 标签比例的分母是选定电池集合，
  Val 标签比例的分母仍是原 Val，身份不跨 split 使用。
- 报告请求比例、实际单位比例、唯一标签数和 pair 数；ceil 可能使小数据上的实际比例偏大。
- 监督 batch 包含 x1/x2、y1/y2、mask1/mask2，未授权端点填零并排除；单调项仅使用两个端点均授权的 pair。
- 监督项分别计算有授权标签端点的 MSE，再对非空端点等权平均；验证按完整池的各端点分母汇总，
  不平均 batch 均值。仅一端有授权标签时不额外乘一半。
- 物理 batch 仅有输入和身份，不构造 y。物理池可以包含监督池对应的输入，不要求两池互斥。
- 带锚点方法另有 `anchor` batch：`x1[A,17]` 为 float32，
  `battery_index[A]`、`cycle_index1[A]` 为 int64，$A$ 是当前物理池电池数。
  其中没有 y 或标签 mask；固定 SOH 目标只由 Task 配置提供。

量化恢复训练按较大池长度确定每轮步数，小池按参考循环规则取样；这种训练会重复暴露少标签样本，
不等于增加标签预算。验证独立遍历两池，不重复小池样本。

`validation_label_fraction=null` 默认对有标签方法使用完整原 Val，对两个物理零标签方法使用零标签原 Val；
必要时可显式设置验证标签比例，仍独立于训练电池筛选并记录实际预算。
零标签方法的 Train/Val 均不索引 NPZ 的 y 键，也不在训练期间计算标签回归指标。
非零视图准备需要读取源 split 的整块 y 数组，但只将授权元素复制给训练；
原 NPZ 的输入也按 split 解压后过滤，不宣称准备过程从未读取集合外的数组字节或未授权标签。
监督 batch 的未授权真实值不会暴露给模型。摘要中的文件哈希也会读取 NPZ 原始文件字节。

训练 DataModule 不打开 Test。全部资产冻结后才进行完整 Val/Test 标签评价，结果不反馈选模。
“零标签”仅指当前校准步骤，不涵盖基础模型或上游剪枝微调；级联资产保留上游来源与预算。
有标签方法默认使用完整 Val 选模，因此标签比例应称“训练标签预算”，验证标签数量单独报告。
视图清单升级为 v2；源身份、训练电池或物理池范围变化不能作为原 checkpoint 的同一训练续跑，
旧 v1 视图 checkpoint 也不会被静默当作新协议恢复。
锚点方法在 v2 清单中增加可选 `physical_anchor`，记录策略、数量、电池编号、循环坐标、
输入摘要和“配置先验而非观测标签”的来源。checkpoint 另外核对锚点目标和权重；
改变方法、锚点输入/策略或先验参数都不能作为原训练续跑，其他方法的目标身份保持不变。

## 5. 配置与最小使用

输入必须是明确的 `runs/` 内资产清单，例中的路径需替换为实际文件。
首版预算维度在 `calibration`，训练超参在具名训练配方或 `training.overrides`；
源码不硬编码实验矩阵。

阶段配置将 `calibration.train_battery_counts` 与 `battery_selection_seeds` 展开为电池选择矩阵，
再组合方法、标签比例和训练 seed。也可用 `calibration.train_battery_indices` 指定固定集合，
此时 counts 必须保留 `[null]`。全部电池/显式编号不依赖选择 seed，不因此重复展开相同实验。
不同选择 seed 不保证产生不同集合，应核对实际编号；不同电池选择分组统计，不冒充独立训练 seed。

严格少电池方案：

```bash
uv run --frozen python workflows/postcalibration/run.py \
  --config-name=postcalibration/soh_few_battery \
  'sources=[{id:M25_R8_B4,manifest_path:runs/ASSET/manifest.yaml}]' \
  'calibration.train_battery_counts=[1,2,3]' \
  'calibration.battery_selection_seeds=[0,1]' \
  'evaluation.splits=[val]' \
  'training.overrides=["runtime=cpu","trainer.max_epochs=2","trainer.limit_train_batches=2","runtime.dataloader.num_workers=0"]'
```

仅训练指定电池，并使用这些电池内 10% 的循环标签：

```bash
uv run --frozen dltrain --config-name=training/soh_lut_postcalibration \
  model.manifest_path=runs/ASSET/manifest.yaml \
  'data.train_battery_indices=[0,2]' data.physics_scope=selected \
  data.label_unit=cycle data.label_fraction=0.1
```

若需要“少标签但完整 Train 无标签输入”的对照，明确改为 `data.physics_scope=all_train`，
阶段入口对应 `calibration.physics_scope=all_train`。单次配方也可用 `data.train_battery_count=2`
配合 `data.battery_selection_seed` 选电池；两种入口使用相同选择函数。

当前阶段脚本直接消费 `postcalibration/` 下的具名配置。调用时显式传 `--config-name`，
不使用尚未接入的默认 `workflow/soh_postcalibration`：

```bash
uv run --frozen python workflows/postcalibration/run.py --validate-only \
  --config-name=postcalibration/soh_pikan \
  'sources=[{id:M25_R8_B4,manifest_path:runs/ASSET/manifest.yaml}]'
```

小规模 CPU 闭环，完整评价 Val，但不访问 Test：

```bash
uv run --frozen python workflows/postcalibration/run.py \
  --config-name=postcalibration/soh_pikan \
  'sources=[{id:M25_R8_B4,manifest_path:runs/ASSET/manifest.yaml}]' \
  'calibration.label_fractions=[0.0,0.1]' \
  'evaluation.splits=[val]' \
  'training.overrides=["runtime=cpu","trainer.max_epochs=2","trainer.limit_train_batches=2","runtime.dataloader.num_workers=0"]'
```

正式阶段默认评价完整 Val/Test，不能用缩减训练路径的通过宣称正式精度恢复。
在真实 Test 上执行后不得根据结果修改同一候选面板再宣称无反馈评价。

独立零标签量化训练：

```bash
uv run --frozen dltrain --config-name=training/soh_lut_postcalibration \
  model.manifest_path=runs/ASSET/manifest.yaml \
  task.method=physics_only data.label_fraction=0
```

独立 Physics-only＋物理锚点训练：

```bash
uv run --frozen dltrain --config-name=training/soh_lut_postcalibration \
  model.manifest_path=runs/ASSET/manifest.yaml \
  task.method=physics_anchor data.label_fraction=0 \
  task.anchor_soh=1.0 task.anchor_weight=1.0
```

未校准、纯物理与带锚点方法的配置化对照（执行前先用 `--validate-only` 检查矩阵）：

```bash
uv run --frozen python workflows/postcalibration/run.py --validate-only \
  --config-name=postcalibration/soh_physics_anchor \
  'sources=[{id:M25_R8_B4,manifest_path:runs/ASSET/manifest.yaml}]'
```

去掉 `--validate-only` 才会训练。需要修改先验时通过
`training.overrides` 传递 `task.anchor_soh`、`task.anchor_weight`；默认矩阵不因新增方法而扩大。
该具名方案继承原数据、资源和训练预算，不默认运行全 M/R/B 矩阵。

独立剪枝微调仍使用 `training/soh_pruned_pikan`。若手动将其改为任一零标签物理方法，
须同时设置 `task.beta=0 task.profile=recovery task.monitor=val_objective`；
阶段 runner 自动进行这一转换。恢复训练使用原次训练 `run.ckpt_path`，不改用校准后资产作为原源；
checkpoint 核对源资产摘要、数据视图和目标语义，改变标签预算需要新训练。

`cascade.enabled=true` 为每个紧凑父状态重新调用纯 Compression，再调用 LUT 后校准。
通过 `cascade.overrides` 限制 R/B 及转换资源。子过程不执行最终评价，父阶段在全部后代冻结后统一评价。
对于已校准且显式限制了训练电池的紧凑父模型，其 LUT 后代沿用同一实际电池集合，不重新扩大范围。
这个选项会扩大训练矩阵，必须显式控制预算；不会自动沿用校准前的旧 LUT。

## 6. 性能、拐点与标准产物

回归复用 `SOHRegressionMetric`，按 x1/y1 统计 MAE/MAPE/MSE/RMSE/count。
SOH 为比例，MAPE 为比例，不隐式乘 100。轨迹按电池/循环去重，优先 x1 并补末端 x2；
百分比拐点误差沿用 [基线协议](baseline_experiment.md)：

$$E_{\mathrm{knee}}=100|\hat c_{\mathrm{knee}}-c_{\mathrm{knee}}|/(c_{\max}-c_{\min})$$

真实拐点缺失为空，预测缺失罚 100%；可评价电池按真实曲线决定，电池等权，
再对配置的校准 seed 报均值、样本标准差和有效数。单 seed 标准差为空，不填零。
当前 seed 统计表示对每个明确上游资产的校准随机性，不冒充基础预训练的独立 seed 统计。
配对变化为“校准后减未校准”，越低越好的误差指标负值表示改善。

```text
runs/postcalibration/<name>/<id>/
    config.yaml / provenance.yaml / postcalibration_result.yaml
    jobs/<member>/training_config.yaml / training_result.yaml
    assets/<member>/manifest.yaml / weights.pt
    frozen_models.yaml
    evaluation/<val|test>/
        predictions/<member>.csv
        diagnostics/<member>.yaml
        per_battery_metrics.csv / runs.csv / comparisons.csv
        summary.csv / summary.yaml
```

公共训练目录另外保存 best/last checkpoint、train_result 和 data_views/views.yaml。
阶段指标还记录实际训练电池数量/编号、选择 seed、物理池范围、两池电池数、
实际标签数、更新数、完成 epoch、训练耗时、参数数/表项数和部署张量成本；
成本不是 MCU 实测 Flash/RAM/耗时。未请求评价时明确标记 `evaluation_status=not_requested`。
锚点资产另记录目标、权重、策略与先验来源；评价 `runs.csv`/`summary.yaml` 记录
`anchor_soh`、`anchor_weight`、Train/Val 锚点数量，`summary.csv` 保留目标与权重。
没有锚点的方法对应目标/权重为空、锚点数量为零，不将先验计入观测标签预算。
不自动归档到 record，也不自动重训六个基础模型。

## 7. 验证与限制

`src/soh_pylut/tests/test_postcalibration.py` 使用不依赖参考目录的 CPU fixture，
覆盖嵌套预算、端点去重、未授权标签排除、零标签 NPZ 访问封锁、两池循环、
精确/显式电池选择、不同数量/选择 seed 矩阵、真实 batch 双池隔离、原 Val/Test 不变、
完整 Train 物理池对照、级联电池集合继承及 prepare_views 入口一致性、
原剪枝损失对照、三位宽 PDE 梯度、Data-only 不计算物理、完整参考 LR 轨迹与状态恢复、
多 worker epoch 顺序、标准 epoch 边界续训与源身份核对、
冻结 DDMM/域/scale、整数资产、完整回归与拐点输出、冻结后 Test、未剪枝模型跳过和级联重新采样。
锚点覆盖每电池最早当前端点与并列规则、电池等权损失及梯度、
固定全池锚点每步使用而验证只统计一次、不同 batch_size 下完整验证目标一致、
三位宽与紧凑模型训练、两个零标签方法的标签访问封锁、严格子集/完整 Train 物理池、
原 Val 独立、级联锚点范围继承、先验参数变更拒绝续训和资产/CSV 元数据。
压缩算法及原硬前向对照继续由 `test_compression*.py` 覆盖。验证命令：

```bash
uv run --frozen pytest -q
```

工程闭环不保证精度改善。真实 HUST 正式预算、多 seed 结果、跨数据集迁移、
物理锚点先验的实际有效性、Float 表训练、scale 联合 QAT、硬件部署及统计显著性不属于已验证能力。
