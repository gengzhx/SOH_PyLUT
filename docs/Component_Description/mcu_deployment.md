# MCU 部署与性能评价组件

## 1. 职责与支持边界

本组件负责将已训练或压缩/后校准后的 SOH 解网络（剥离训练期 `DDMM`）原样导出为嵌入式 C 代码，完成真实 MCU 部署空间统计、宿主机一致性门禁与测速、云端 Wokwi CLI 仿真及本地物理开发板（RP2040 与 ESP32-S3）烧录测速，并支持 105 个压缩配置 × 双 MCU 的批量工作流编排。

- **五类支持模型表示**：原始稠密 `BSplineKAN`（`dense`）、仅剪枝紧凑 `CompactKAN`（`compact`）、仅量化/剪枝量化 `CompactKAN`（`quantized_compact`，`B4/B8/B16`）、Float LUT（`float_lut`）与 `B4/B8/B16` 量化 `LUTKAN`（`quantized_lut`），均原样部署，不做额外预优化。`configs/workflow/soh_deployment.yaml` 通过 `include_{dense,prune_only,quant_only,lut_only,float_lut,mrb_quant_lut}` 精确控制批量评测范围。
- **两款目标硬件**：
  - `rp2040`（Raspberry Pi Pico，Cortex-M0+ @ 133 MHz，无硬件 FPU，2 MB Flash / 264 KB SRAM，配套 `TK013F0320` 1.3" ST7789 240×240 SPI1 彩屏）；
  - `esp32s3`（`XH-S3E-AI_V1.0` ESP32-S3-N16R8，Xtensa LX7 @ 240 MHz，单精度 FPU，16 MB Flash / 320 KB 片内 SRAM，配套 0.96" SSD1306 128×64 I2C OLED `GPIO41/42`）。

## 2. 源码与配置结构

| 路径 | 职责 |
| --- | --- |
| `src/soh_pylut/deployment/loader.py` | 统一加载 `.pt` 资产或 `best.ckpt`，剥离 `DDMM` 提取纯净解网络 |
| `src/soh_pylut/deployment/codegen.py` | 原样生成 `case_data.h`、`B4` 有符号 nibble 打包及纯模型 `payload_bytes` 核算 |
| `src/soh_pylut/deployment/firmware/` | 自包含 Arduino 固件（`main.cpp`、`font6x8.h`、`display_st7789.h`、`display_ssd1306.h`） |
| `src/soh_pylut/deployment/builder.py`、`size.py`、`targets.py` | PlatformIO 共享增量编译、三级体积核算（`payload_bytes` / ELF `.rodata.soh_model` / 空骨架差分 / 完整固件）与 FPU 审计 |
| `src/soh_pylut/deployment/protocol.py`、`host_benchmark.py` | 串口 `SOH_MCU_JSON` 解析、多维延迟统计、`g++` 逐层一致性核验与 PyTorch CPU 测速 |
| `src/soh_pylut/deployment/wokwi.py`、`hardware.py` | 云端 `wokwi-cli` 仿真（含代理桥接、缓存、配额熔断）与物理板串口自动连刷采集 |
| `src/soh_pylut/runners/deploy.py`、`evaluation/deployment.py` | 单模型 `run_deploy`（CLI `dldeploy`）、终端对比表展示与 Pareto 报表导出 |
| `workflows/deployment/{run,stage}.py`、`configs/workflow/soh_deployment.yaml` | 105 配置 × 双 MCU 五阶段批量评测工作流（默认 `smoke_tags` 保护云端配额） |

## 3. 最小用法

单模型部署与体积/宿主机/云端仿真：

```bash
uv run --frozen dldeploy \
  source.checkpoint=runs/soh_pikan/TRAIN_RUN/checkpoints/best.ckpt \
  targets='[esp32s3]'
```

105 配置批量工作流（默认仅跑 `smoke_tags` 防耗尽 Wokwi 配额，全量编译测体积可设 `smoke_tags=null`）：

```bash
uv run --frozen python workflows/deployment/run.py \
  compression_index=runs/workflows/compression/.../compressed_models.yaml \
  'steps=[export_and_host,build_and_size,summarize]'
```

## 4. 已执行验证与限制

- 单元测试 `src/soh_pylut/tests/test_deployment.py` 覆盖五类模型表示（含 B4/B8/B16 `quantized_compact`）C 导出、B4 nibble 打包、`g++` 逐层一致性、按 `compression_type` 筛选、GNU Map 体积核算、串口协议、Wokwi 缓存与小规模端到端工作流。
- 实机交叉编译已验证 `esp32s3` 空骨架与真实稠密 `BSplineKAN` 模型（`.rodata.soh_model` 与 `payload_bytes` 逐字节对齐，FPU 指令审计通过）。
- RP2040 交叉编译依赖首次运行联网拉取 `raspberrypi` PlatformIO 平台包；物理开发板串口烧录与屏幕显示需接入实体板验证。
