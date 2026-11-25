#pragma once
#include <Arduino.h>
#include <Wire.h>
#include <stdio.h>
#include <string.h>
#include "font6x8.h"

// XH-S3E-AI_V1.0 SSD1306 128x64 I2C OLED pinout (addr 0x3C, X/Y mirrored)
#ifndef SOH_OLED_SDA
#define SOH_OLED_SDA 41
#endif
#ifndef SOH_OLED_SCL
#define SOH_OLED_SCL 42
#endif
#ifndef SOH_OLED_ADDR
#define SOH_OLED_ADDR 0x3C
#endif

static bool soh_oled_ready = false;

static inline void soh_ssd1306_cmd(uint8_t cmd) {
  Wire.beginTransmission(SOH_OLED_ADDR);
  Wire.write(0x00);
  Wire.write(cmd);
  Wire.endTransmission();
}

static inline bool soh_display_init() {
  Wire.begin(SOH_OLED_SDA, SOH_OLED_SCL, 400000);
  Wire.beginTransmission(SOH_OLED_ADDR);
  if (Wire.endTransmission() != 0) {
    soh_oled_ready = false;
    return false;
  }
  const uint8_t init_seq[] = {
    0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40,
    0x8D, 0x14, 0x20, 0x00, 0xA1, 0xC8, 0xDA, 0x12,
    0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF
  };
  for (uint8_t i = 0; i < sizeof(init_seq); ++i) {
    soh_ssd1306_cmd(init_seq[i]);
  }
  soh_oled_ready = true;
  return true;
}

static inline void soh_display_latency(float median_us) {
  if (!soh_oled_ready) return;
  uint8_t buf[128 * 8];
  memset(buf, 0, sizeof(buf));

  char text[64];
  snprintf(text, sizeof(text), "Average inference latency: %.3f ms", (double)median_us / 1000.0);

  int col = 0;
  int page = 2;
  for (int i = 0; text[i] != '\0'; ++i) {
    if (col + 6 > 128) {
      col = 0;
      page += 2;
    }
    if (page >= 8) break;
    char ch = text[i];
    if (ch < 0x20 || ch > 0x7E) ch = ' ';
    const uint8_t* glyph = SOH_FONT6X8[ch - 0x20];
    for (int c = 0; c < 6; ++c) {
      buf[page * 128 + col + c] = glyph[c];
    }
    col += 6;
  }

  for (uint8_t p = 0; p < 8; ++p) {
    soh_ssd1306_cmd(0xB0 + p);
    soh_ssd1306_cmd(0x00);
    soh_ssd1306_cmd(0x10);
    for (uint8_t off = 0; off < 128; off += 16) {
      Wire.beginTransmission(SOH_OLED_ADDR);
      Wire.write(0x40);
      Wire.write(&buf[p * 128 + off], 16);
      Wire.endTransmission();
    }
  }
}
