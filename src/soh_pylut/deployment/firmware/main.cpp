#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "case_data.h"

#if defined(ARDUINO_ARCH_RP2040) || defined(ARDUINO_ARCH_MBED_RP2040) || defined(ARDUINO_RASPBERRY_PI_PICO)
#if defined(__has_include)
#if __has_include(<pico/bootrom.h>)
#include <pico/bootrom.h>
#define SOH_HAS_PICO_BOOTROM 1
#endif
#endif
#endif

#if defined(SOH_DISPLAY_ST7789)
#include "display_st7789.h"
#elif defined(SOH_DISPLAY_SSD1306)
#include "display_ssd1306.h"
#else
static inline bool soh_display_init() { return false; }
static inline void soh_display_latency(float) {}
#endif

static volatile float soh_sink = 0.0f;

static uint32_t soh_last_raw[SOH_REPEATS] = {0};
static float soh_last_max_abs = 0.0f;
static uint32_t soh_last_clamp_count = 0;
static uint32_t soh_last_overflow_count = 0;
static uint32_t soh_last_nonfinite_count = 0;
static bool soh_last_display_online = false;
static bool soh_has_result = false;
static uint32_t soh_last_ready_ms = 0;
static char soh_cmd_buf[32] = {0};
static size_t soh_cmd_len = 0;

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

static void soh_emit_result() {
  if (!soh_has_result) return;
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
  soh_print_u32_array(soh_last_raw, SOH_REPEATS);
  Serial.print(",\"expected_max_abs\":");
  Serial.print(soh_last_max_abs, 8);
  Serial.print(",\"clamp_count\":");
  Serial.print(soh_last_clamp_count);
  Serial.print(",\"overflow_count\":");
  Serial.print(soh_last_overflow_count);
  Serial.print(",\"nonfinite_count\":");
  Serial.print(soh_last_nonfinite_count);
  Serial.print(",\"display_online\":");
  Serial.print(soh_last_display_online ? "true" : "false");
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

static void soh_execute_benchmark() {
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

  for (int rep = 0; rep < SOH_REPEATS; ++rep) {
    const uint32_t begin = (uint32_t)micros();
    for (int inner = 0; inner < SOH_INNER; ++inner) {
      for (int row = 0; row < SOH_INPUT_COUNT; ++row) {
        soh_model_forward(SOH_INPUTS + row * SOH_INPUT_DIM, out, &clamp_count, &overflow_count);
        soh_sink += out[0];
      }
    }
    soh_last_raw[rep] = (uint32_t)((uint32_t)micros() - begin);
    soh_progress("repeat", rep);
  }

  uint32_t sorted[SOH_REPEATS];
  for (int i = 0; i < SOH_REPEATS; ++i) sorted[i] = soh_last_raw[i];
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

  soh_last_max_abs = max_abs;
  soh_last_clamp_count = clamp_count;
  soh_last_overflow_count = overflow_count;
  soh_last_nonfinite_count = nonfinite_count;
  soh_last_display_online = display_online;
  soh_has_result = true;
}

static void soh_reboot_to_bootsel() {
  Serial.println("SOH_MCU_BOOTSEL_ACK");
  Serial.flush();
  delay(50);
#if defined(SOH_HAS_PICO_BOOTROM)
  reset_usb_boot(0, 0);
#elif defined(ARDUINO_ARCH_RP2040) || defined(ARDUINO_ARCH_MBED_RP2040) || defined(ARDUINO_RASPBERRY_PI_PICO)
  typedef void* (*rom_table_lookup_fn)(uint16_t* table, uint32_t code);
  typedef void (*reset_usb_boot_fn)(uint32_t, uint32_t);
  rom_table_lookup_fn lookup = (rom_table_lookup_fn)(uintptr_t)(*(uint16_t*)0x00000018);
  uint16_t* func_table = (uint16_t*)(uintptr_t)(*(uint16_t*)0x00000014);
  reset_usb_boot_fn fn = (reset_usb_boot_fn)lookup(func_table, (uint32_t)('U' | ('B' << 8)));
  if (fn) fn(0, 0);
#endif
}

static void soh_handle_command(const char* cmd) {
  if (strcmp(cmd, "DUMP") == 0) {
    soh_emit_result();
  } else if (strcmp(cmd, "RUN") == 0) {
    soh_execute_benchmark();
    soh_emit_result();
  } else if (strcmp(cmd, "BOOTSEL") == 0 || strcmp(cmd, "REBOOT_BOOTSEL") == 0) {
    soh_reboot_to_bootsel();
  }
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
  soh_execute_benchmark();
  soh_emit_result();
  soh_last_ready_ms = (uint32_t)millis();
}

void loop() {
  while (Serial.available() > 0) {
    const int ch = Serial.read();
    if (ch == '\r' || ch == '\n') {
      if (soh_cmd_len > 0) {
        soh_cmd_buf[soh_cmd_len] = '\0';
        soh_handle_command(soh_cmd_buf);
        soh_cmd_len = 0;
      }
    } else if (soh_cmd_len + 1 < sizeof(soh_cmd_buf)) {
      soh_cmd_buf[soh_cmd_len++] = (char)ch;
    }
  }

  const uint32_t now = (uint32_t)millis();
  if ((uint32_t)(now - soh_last_ready_ms) >= 300U) {
    soh_last_ready_ms = now;
    Serial.print("SOH_MCU_READY:");
    Serial.print(SOH_CASE_ID);
    Serial.print(':');
    Serial.println(SOH_PAYLOAD_DIGEST);
    Serial.flush();
  }
  delay(10);
}
