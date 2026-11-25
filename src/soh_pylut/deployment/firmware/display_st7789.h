#pragma once
#include <Arduino.h>
#include <SPI.h>
#include <stdio.h>
#include "font6x8.h"

// TK013F0320 1.3" ST7789 (240x240 RGB565) pinout on RP2040 Pico expansion board
#ifndef SOH_LCD_MOSI
#define SOH_LCD_MOSI 11
#endif
#ifndef SOH_LCD_SCK
#define SOH_LCD_SCK 10
#endif
#ifndef SOH_LCD_CS
#define SOH_LCD_CS 9
#endif
#ifndef SOH_LCD_DC
#define SOH_LCD_DC 8
#endif
#ifndef SOH_LCD_RST
#define SOH_LCD_RST 12
#endif
#ifndef SOH_LCD_BL
#define SOH_LCD_BL 13
#endif

#if defined(ARDUINO_ARCH_MBED) || defined(ARDUINO_ARCH_MBED_RP2040)
static arduino::MbedSPI soh_lcd_spi(
    NC,
    digitalPinToPinName(SOH_LCD_MOSI),
    digitalPinToPinName(SOH_LCD_SCK));
#define SOH_LCD_SPI soh_lcd_spi
#else
#define SOH_LCD_SPI SPI1
#endif

static inline void soh_st7789_cmd(uint8_t cmd) {
  digitalWrite(SOH_LCD_DC, LOW);
  digitalWrite(SOH_LCD_CS, LOW);
  SOH_LCD_SPI.transfer(cmd);
  digitalWrite(SOH_LCD_CS, HIGH);
}

static inline void soh_st7789_data8(uint8_t data) {
  digitalWrite(SOH_LCD_DC, HIGH);
  digitalWrite(SOH_LCD_CS, LOW);
  SOH_LCD_SPI.transfer(data);
  digitalWrite(SOH_LCD_CS, HIGH);
}

static inline void soh_st7789_window(uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1) {
  soh_st7789_cmd(0x2A);
  soh_st7789_data8(x0 >> 8); soh_st7789_data8(x0 & 0xFF);
  soh_st7789_data8(x1 >> 8); soh_st7789_data8(x1 & 0xFF);
  soh_st7789_cmd(0x2B);
  soh_st7789_data8(y0 >> 8); soh_st7789_data8(y0 & 0xFF);
  soh_st7789_data8(y1 >> 8); soh_st7789_data8(y1 & 0xFF);
  soh_st7789_cmd(0x2C);
}

static inline void soh_st7789_fill_rect(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color) {
  soh_st7789_window(x, y, x + w - 1, y + h - 1);
  const uint8_t hi = (uint8_t)(color >> 8);
  const uint8_t lo = (uint8_t)(color & 0xFF);
  digitalWrite(SOH_LCD_DC, HIGH);
  digitalWrite(SOH_LCD_CS, LOW);
  for (uint32_t i = 0; i < (uint32_t)w * h; ++i) {
    SOH_LCD_SPI.transfer(hi);
    SOH_LCD_SPI.transfer(lo);
  }
  digitalWrite(SOH_LCD_CS, HIGH);
}

static inline void soh_st7789_draw_char(uint16_t x, uint16_t y, char ch, uint8_t scale, uint16_t fg, uint16_t bg) {
  if (ch < 0x20 || ch > 0x7E) ch = ' ';
  const uint8_t* glyph = SOH_FONT6X8[ch - 0x20];
  const uint16_t w = 6 * scale;
  const uint16_t h = 8 * scale;
  soh_st7789_window(x, y, x + w - 1, y + h - 1);
  digitalWrite(SOH_LCD_DC, HIGH);
  digitalWrite(SOH_LCD_CS, LOW);
  for (uint8_t row = 0; row < 8; ++row) {
    for (uint8_t sy = 0; sy < scale; ++sy) {
      for (uint8_t col = 0; col < 6; ++col) {
        const uint16_t c = (glyph[col] & (1U << row)) ? fg : bg;
        const uint8_t hi = (uint8_t)(c >> 8);
        const uint8_t lo = (uint8_t)(c & 0xFF);
        for (uint8_t sx = 0; sx < scale; ++sx) {
          SOH_LCD_SPI.transfer(hi);
          SOH_LCD_SPI.transfer(lo);
        }
      }
    }
  }
  digitalWrite(SOH_LCD_CS, HIGH);
}

static inline void soh_st7789_draw_text(uint16_t x, uint16_t y, const char* text, uint8_t scale, uint16_t fg, uint16_t bg) {
  uint16_t cx = x;
  uint16_t cy = y;
  const uint16_t step_x = 6 * scale;
  const uint16_t step_y = 10 * scale;
  for (int i = 0; text[i] != '\0'; ++i) {
    if (text[i] == '\n' || cx + step_x > 240) {
      cx = x;
      cy += step_y;
      if (text[i] == '\n') continue;
    }
    if (cy + 8 * scale > 240) break;
    soh_st7789_draw_char(cx, cy, text[i], scale, fg, bg);
    cx += step_x;
  }
}

static inline bool soh_display_init() {
  pinMode(SOH_LCD_CS, OUTPUT);
  pinMode(SOH_LCD_DC, OUTPUT);
  pinMode(SOH_LCD_RST, OUTPUT);
  pinMode(SOH_LCD_BL, OUTPUT);
  digitalWrite(SOH_LCD_CS, HIGH);
  digitalWrite(SOH_LCD_BL, HIGH);

#if !defined(ARDUINO_ARCH_MBED) && !defined(ARDUINO_ARCH_MBED_RP2040)
  SOH_LCD_SPI.setSCK(SOH_LCD_SCK);
  SOH_LCD_SPI.setTX(SOH_LCD_MOSI);
#endif
  SOH_LCD_SPI.begin();
  SOH_LCD_SPI.beginTransaction(SPISettings(40000000, MSBFIRST, SPI_MODE0));

  digitalWrite(SOH_LCD_RST, HIGH); delay(20);
  digitalWrite(SOH_LCD_RST, LOW);  delay(20);
  digitalWrite(SOH_LCD_RST, HIGH); delay(20);

  soh_st7789_cmd(0x36); soh_st7789_data8(0x70);
  soh_st7789_cmd(0x3A); soh_st7789_data8(0x05);
  soh_st7789_cmd(0x21);
  soh_st7789_cmd(0x11);
  delay(20);
  soh_st7789_cmd(0x29);
  soh_st7789_fill_rect(0, 0, 240, 240, 0x0000);
  return true;
}

static inline void soh_display_latency(float median_us) {
  char line[64];
  snprintf(line, sizeof(line), "Average inference latency: %.3f ms", (double)median_us / 1000.0);
  soh_st7789_fill_rect(0, 0, 240, 240, 0x0000);
  soh_st7789_draw_text(8, 96, line, 2, 0x07E0, 0x0000);
}
