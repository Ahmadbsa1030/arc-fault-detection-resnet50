// ============================================================
// ESP32 DAQ - Arc Fault Detection @ 3000 Hz
// Metode: Hardware Timer Interrupt (ESP32 Core V3.x)
// Baud Rate: 250000 | SPI: 2 MHz | Output: Integer murni 0-1023
// ============================================================

#include <Arduino.h>
#include <SPI.h>

// --- Konfigurasi Pin MCP3008 ---
#define CS_PIN    5      // Chip Select
#define SPI_FREQ  2000000 // 2 MHz

// --- Konfigurasi Sampling ---
#define SAMPLE_RATE_HZ  3000
#define TIMER_INTERVAL_US  (1000000 / SAMPLE_RATE_HZ)  // = 333 µs

// --- Objek Timer ---
hw_timer_t *samplingTimer = NULL;
portMUX_TYPE timerMux = portMUX_INITIALIZER_UNLOCKED;

// --- Flag ISR (volatile agar tidak di-cache compiler) ---
volatile bool sampleReady = false;

// ============================================================
// INTERRUPT SERVICE ROUTINE (ISR)
// Hanya set flag — DILARANG melakukan I/O di dalam ISR!
// ============================================================
void IRAM_ATTR onSamplingTimer() {
  portENTER_CRITICAL_ISR(&timerMux);
  sampleReady = true;
  portEXIT_CRITICAL_ISR(&timerMux);
}

// ============================================================
// Fungsi baca ADC MCP3008 via SPI
// Channel 0 (single-ended), mengembalikan nilai 0-1023
// ============================================================
uint16_t readMCP3008(uint8_t channel) {
  uint8_t txBuf[3];
  uint8_t rxBuf[3];

  // Format command byte MCP3008: Start bit + SGL/DIFF + D2D1D0
  txBuf[0] = 0x01;                          // Start bit
  txBuf[1] = (0x08 | channel) << 4;         // SGL=1, channel select
  txBuf[2] = 0x00;                          // Padding

  digitalWrite(CS_PIN, LOW);
  SPI.transferBytes(txBuf, rxBuf, 3);
  digitalWrite(CS_PIN, HIGH);

  // Gabungkan 10-bit hasil (bit 1-0 dari byte ke-2 + byte ke-3)
  uint16_t result = ((rxBuf[1] & 0x03) << 8) | rxBuf[2];
  return result;
}

// ============================================================
// SETUP
// ============================================================
void setup() {
  Serial.begin(250000);
  
  // Inisialisasi SPI
  SPI.begin();
  SPI.setFrequency(SPI_FREQ);
  SPI.setDataMode(SPI_MODE0);
  SPI.setBitOrder(MSBFIRST);
  pinMode(CS_PIN, OUTPUT);
  digitalWrite(CS_PIN, HIGH);

  // =====================================================
  // INISIALISASI TIMER UNTUK ESP32 CORE VERSI 3.x.x
  // =====================================================
  
  // 1. Set frekuensi dasar timer ke 1 MHz (1 tick = 1 mikrodetik)
  samplingTimer = timerBegin(1000000); 
  
  // 2. Pasang fungsi interrupt-nya
  timerAttachInterrupt(samplingTimer, &onSamplingTimer);
  
  // 3. Set alarm berbunyi setiap 333 mikrodetik, auto-reload = true, unlimited (0)
  timerAlarm(samplingTimer, TIMER_INTERVAL_US, true, 0);
}

// ============================================================
// LOOP UTAMA
// Cek flag ISR, lalu baca ADC dan kirim via Serial
// ============================================================
void loop() {
  bool doSample = false;

  portENTER_CRITICAL(&timerMux);
  if (sampleReady) {
    sampleReady = false;
    doSample = true;
  }
  portEXIT_CRITICAL(&timerMux);

  if (doSample) {
    uint16_t adcValue = readMCP3008(0); // Channel 0
    Serial.println(adcValue);           // Output: integer murni, satu per baris
  }
}