#include <Arduino.h>
#include <math.h>
#include <stdint.h>

#include "case_data.h"

#if defined(SOH_DISPLAY_ST7789)
#include "display_st7789.h"
#elif defined(SOH_DISPLAY_SSD1306)
#include "display_ssd1306.h"
#else
static inline bool soh_display_init() { return false; }
static inline void soh_display_latency(float) {}
#endif

static volatile float soh_sink = 0.0f;

static void soh_print_u32_array(const uint32_t* values, int count) {
  Serial.print('[');
  for (int i = 0; i < count; ++i) {
    if (i) Serial.print(',');
    Serial.print(values[i]);
  }
  Serial.print(']');
}

static void soh_progress(const char* phase, int value) {
  Serial.print("SOH_MCU_PROGRESS:");
  Serial.print(SOH_CASE_ID);
  Serial.print(':');
  Serial.print(phase);
  Serial.print(':');
  Serial.println(value);
  Serial.flush();
}

static void soh_run_benchmark() {
  const bool display_online = soh_display_init();
  float out[1] = {0.0f};
  uint32_t clamp_count = 0;
  uint32_t overflow_count = 0;
  uint32_t nonfinite_count = 0;
  float max_abs = 0.0f;

  for (int row = 0; row < SOH_INPUT_COUNT; ++row) {
    soh_model_forward(SOH_INPUTS + row * SOH_INPUT_DIM, out, &clamp_count, &overflow_count);
    const float err = fabsf(out[0] - SOH_EXPECTED[row]);
    if (err > max_abs) max_abs = err;
    if (!isfinite(out[0])) ++nonfinite_count;
  }
  soh_progress("parity", SOH_INPUT_COUNT);

  for (int w = 0; w < SOH_WARMUP; ++w) {
    for (int row = 0; row < SOH_INPUT_COUNT; ++row) {
      soh_model_forward(SOH_INPUTS + row * SOH_INPUT_DIM, out, &clamp_count, &overflow_count);
    }
  }
  soh_progress("warmup", SOH_WARMUP);

  uint32_t raw[SOH_REPEATS];
  for (int rep = 0; rep < SOH_REPEATS; ++rep) {
    const uint32_t begin = (uint32_t)micros();
    for (int inner = 0; inner < SOH_INNER; ++inner) {
      for (int row = 0; row < SOH_INPUT_COUNT; ++row) {
        soh_model_forward(SOH_INPUTS + row * SOH_INPUT_DIM, out, &clamp_count, &overflow_count);
        soh_sink += out[0];
      }
    }
    raw[rep] = (uint32_t)((uint32_t)micros() - begin);
    soh_progress("repeat", rep);
  }

  uint32_t sorted[SOH_REPEATS];
  for (int i = 0; i < SOH_REPEATS; ++i) sorted[i] = raw[i];
  for (int i = 0; i < SOH_REPEATS - 1; ++i) {
    for (int j = i + 1; j < SOH_REPEATS; ++j) {
      if (sorted[j] < sorted[i]) {
        const uint32_t tmp = sorted[i];
        sorted[i] = sorted[j];
        sorted[j] = tmp;
      }
    }
  }
  const float median_total = (SOH_REPEATS % 2 == 1)
      ? (float)sorted[SOH_REPEATS / 2]
      : 0.5f * ((float)sorted[SOH_REPEATS / 2 - 1] + (float)sorted[SOH_REPEATS / 2]);
  const float median_us = median_total / (float)(SOH_INNER * SOH_INPUT_COUNT);
  soh_display_latency(median_us);

  Serial.print("SOH_MCU_JSON:{\"schema_version\":\"soh-mcu-serial-v1\",\"case_id\":\"");
  Serial.print(SOH_CASE_ID);
  Serial.print("\",\"model_tag\":\"");
  Serial.print(SOH_MODEL_TAG);
  Serial.print("\",\"target\":\"");
  Serial.print(SOH_TARGET);
  Serial.print("\",\"representation\":\"");
  Serial.print(SOH_REPRESENTATION);
  Serial.print("\",\"payload_bytes\":");
  Serial.print((uint32_t)SOH_PAYLOAD_BYTES);
  Serial.print(",\"raw_total_us\":");
  soh_print_u32_array(raw, SOH_REPEATS);
  Serial.print(",\"expected_max_abs\":");
  Serial.print(max_abs, 8);
  Serial.print(",\"clamp_count\":");
  Serial.print(clamp_count);
  Serial.print(",\"overflow_count\":");
  Serial.print(overflow_count);
  Serial.print(",\"nonfinite_count\":");
  Serial.print(nonfinite_count);
  Serial.print(",\"display_online\":");
  Serial.print(display_online ? "true" : "false");
  Serial.print(",\"sink\":");
  Serial.print(soh_sink, 8);
  Serial.println("}");
  Serial.flush();

  Serial.print("SOH_MCU_DONE:");
  Serial.print(SOH_CASE_ID);
  Serial.print(':');
  Serial.println(SOH_PAYLOAD_DIGEST);
  Serial.flush();
}

void setup() {
  Serial.begin(115200);
  delay(200);
#if defined(ARDUINO_ARCH_ESP32)
  disableLoopWDT();
  disableCore0WDT();
  disableCore1WDT();
#endif
  soh_progress("begin", 0);
  soh_run_benchmark();
}

void loop() {
  delay(1000);
}
