// ============================================================
//  ESP32 DAQ — Arc Fault Detection Firmware
//  Protocol : Binary, 115200 baud
//  Format   : [0xAA][0xBB][Hi][Lo] per sampel (4 byte)
//  Sync     : Header 0xAA 0xBB dikirim di tiap paket
//  Timer    : Hardware Timer ESP32 Core v3.x, locked @ 3000 Hz
//  ADC      : MCP3008 via SPI, Channel 0, 10-bit (0–1023)
// ============================================================

#include <Arduino.h>
#include <SPI.h>

// ─── Pin & SPI ────────────────────────────────────────────────────────────
#define CS_PIN       5
#define SPI_FREQ     2000000   // 2 MHz — cukup untuk MCP3008 @ 3kHz

// ─── Sync Header ──────────────────────────────────────────────────────────
// 0xAA 0xBB dipilih karena pasangan ini hampir mustahil muncul secara
// kebetulan pada data ADC 10-bit yang dikemas sebagai big-endian int16.
// Nilai ADC maksimum = 1023 (0x03FF). Byte high: 0x03 maks, TIDAK pernah
// mencapai 0xAA. Oleh karena itu, Python bisa memakai pola ini sebagai
// jangkar sinkronisasi yang aman.
#define SYNC_BYTE_1  0xAA
#define SYNC_BYTE_2  0xBB

// ─── Timer & Sampling ─────────────────────────────────────────────────────
#define SAMPLE_RATE_HZ     3000
#define TIMER_INTERVAL_US  (1000000 / SAMPLE_RATE_HZ)  // = 333 µs

hw_timer_t       *samplingTimer = NULL;
portMUX_TYPE      timerMux      = portMUX_INITIALIZER_UNLOCKED;
volatile bool     sampleReady   = false;

// ─── Paket biner 4 byte (pre-alokasi static) ──────────────────────────────
// Header tidak pernah berubah; hanya [2] dan [3] yang di-update tiap sampel.
static uint8_t packet[4] = { SYNC_BYTE_1, SYNC_BYTE_2, 0x00, 0x00 };

// ============================================================
//  ISR — HANYA set flag, zero I/O, zero heap allocation
// ============================================================
void IRAM_ATTR onSamplingTimer() {
    portENTER_CRITICAL_ISR(&timerMux);
    sampleReady = true;
    portEXIT_CRITICAL_ISR(&timerMux);
}

// ============================================================
//  Baca MCP3008 via SPI — Channel 0, Single-Ended, 10-bit
// ============================================================
uint16_t readMCP3008(uint8_t channel) {
    uint8_t tx[3];
    uint8_t rx[3];

    tx[0] = 0x01;
    tx[1] = (uint8_t)((0x08 | (channel & 0x07)) << 4);
    tx[2] = 0x00;

    digitalWrite(CS_PIN, LOW);
    SPI.transferBytes(tx, rx, 3);
    digitalWrite(CS_PIN, HIGH);

    // 10-bit result: bit 9–8 di rx[1] (mask 0x03), bit 7–0 di rx[2]
    return (uint16_t)(((rx[1] & 0x03) << 8) | rx[2]);
}

// ============================================================
//  SETUP
// ============================================================
void setup() {
    // 115200 baud — paling stabil untuk driver ttyUSBx di Linux
    // Throughput: 3000 Hz × 4 byte = 12.000 byte/s → occupancy ~10%
    Serial.begin(115200);

    // ── SPI Init ──────────────────────────────────────────────────────────
    SPI.begin();
    SPI.setFrequency(SPI_FREQ);
    SPI.setDataMode(SPI_MODE0);
    SPI.setBitOrder(MSBFIRST);
    pinMode(CS_PIN, OUTPUT);
    digitalWrite(CS_PIN, HIGH);

    // ── Hardware Timer (ESP32 Arduino Core v3.x) ──────────────────────────
    // timerBegin(1000000) → clock = 1 MHz → resolusi 1 µs per tick
    samplingTimer = timerBegin(1000000);
    timerAttachInterrupt(samplingTimer, &onSamplingTimer);
    // Auto-reload, repeat tak terbatas (arg ke-3 = 0)
    timerAlarm(samplingTimer, TIMER_INTERVAL_US, true, 0);

    delay(200);   // Beri waktu USB CDC enumerate di sisi Jetson
}

// ============================================================
//  LOOP UTAMA — polling flag ISR → ADC → kirim biner 4 byte
// ============================================================
void loop() {
    bool doSample = false;

    portENTER_CRITICAL(&timerMux);
    if (sampleReady) {
        sampleReady = false;
        doSample    = true;
    }
    portEXIT_CRITICAL(&timerMux);

    if (!doSample) return;

    // ── Baca ADC ──────────────────────────────────────────────────────────
    uint16_t adcRaw = readMCP3008(0);

    // ── Susun paket: [0xAA][0xBB][HighByte][LowByte] ─────────────────────
    packet[2] = (uint8_t)(adcRaw >> 8);    // bit 9–8 (maks = 0x03)
    packet[3] = (uint8_t)(adcRaw & 0xFF);  // bit 7–0

    // ── Kirim 4 byte sekaligus (satu write, satu DMA flush) ───────────────
    Serial.write(packet, 4);
}