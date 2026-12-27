import eventlet
eventlet.monkey_patch()

import base64
import os
import queue
import struct
import time
import threading
import warnings
from collections import deque
from typing import Optional, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import serial
import tensorflow as tf
from flask import Flask, render_template
from flask_socketio import SocketIO
from scipy.signal import butter, sosfiltfilt, spectrogram

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


# ══════════════════════════════════════════════════════════════════════════════
#  KONFIGURASI SISTEM
# ══════════════════════════════════════════════════════════════════════════════
SERIAL_PORT = os.environ.get("AFCI_SERIAL_PORT", "/dev/ttyUSB0")
BAUD_RATE   = 115200   # Paling stabil untuk ttyUSBx di Linux

# ─── Sync Pattern ─────────────────────────────────────────────────────────────
# ESP32 mengirim [0xAA][0xBB][Hi][Lo] per sampel.
# Byte Hi ADC 10-bit maks = 0x03 → pola 0xAA 0xBB TIDAK PERNAH muncul di data.
SYNC_BYTE_1  = 0xAA
SYNC_BYTE_2  = 0xBB
BYTES_PER_SAMPLE = 4   # [SYNC_1][SYNC_2][Hi][Lo]

# ─── Sampling & Batching ──────────────────────────────────────────────────────
FS          = 3000
BATCH_SIZE  = 300    # 300 sampel = 100 ms → update dashboard 10 Hz
AI_WINDOW   = 2048   # Jendela STFT untuk inferensi ResNet-50
AI_STRIDE   = 1024   # Sliding 50%

# ─── Konversi ADC ─────────────────────────────────────────────────────────────
# MCP3008 10-bit, Vref = 3.3 V → resolusi 3.3/1023 V/LSB
# ACS712 atau sensor serupa: offset 2048 (12-bit) atau 512 (10-bit)
ADC_BITS         = 10
ADC_VREF         = 3.3         # Volt
ADC_MAX          = (1 << ADC_BITS) - 1          # 1023
MV_PER_LSB       = (ADC_VREF * 1000.0) / ADC_MAX   # ~3.226 mV/LSB
SENSITIVITY_MV_PER_AMP = 7.5   # Sesuaikan dengan sensor arus yang dipakai

# ─── Model AI ─────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("AFCI_MODEL_PATH", "models/ResNet50_ArcFault_V6_1.h5")

LABEL_MAP = {
    0: "ARCING",
    1: "NORMAL",
    2: "SWITCHING",
}

# ─── STFT / Spectrogram ────────────────────────────────────────────────────────
WINDOW    = "hamming"
NPERSEG   = 256
NOVERLAP  = 192
NFFT      = 1024
IMG_SIZE  = 224
THRESHOLD_DB = -50.0

# ─── Filter ─────────────────────────────────────────────────────────────────
LPF_CUTOFF_HZ     = 800
LPF_ORDER         = 4
VIS_LPF_CUTOFF_HZ = 100
VIS_LPF_ORDER     = 4

# ─── Gatekeeper Dinamis ────────────────────────────────────────────────────────
# Baseline sinyal 50 Hz murni pada 3000 Hz sampling dihitung secara analitik.
# RMS sinyal sinus A·sin(2π·50·t) = A/√2.
# Jika amplitudo nominal arus = 1 A_peak → RMS_baseline = 1/√2 ≈ 0.7071 A.
# Atur BASELINE_RMS_AMPS sesuai pengukuran lapangan (bisa dikalibrasi runtime).
BASELINE_RMS_AMPS   = 0.7071   # A — estimasi awal; dikalibrasi secara adaptif
DELTA_RMS_THRESHOLD = 0.02     # 2% deviasi → PASS_TO_AI
BASELINE_UPDATE_ALPHA = 0.001  # EMA smoothing; kecil agar baseline lambat berubah

# ─── Anti-Lag Buffer Drop ─────────────────────────────────────────────────────
BUFFER_DROP_THRESHOLD = int(BATCH_SIZE * 2)

# ─── Pipeline Filter (pre-compute) ──────────────────────────────────────────
_NYQUIST = 0.5 * FS

_LPF_SOS = butter(
    N=LPF_ORDER,
    Wn=LPF_CUTOFF_HZ / _NYQUIST,
    btype="low",
    analog=False,
    output="sos",
)

_VIS_LPF_SOS = butter(
    N=VIS_LPF_ORDER,
    Wn=VIS_LPF_CUTOFF_HZ / _NYQUIST,
    btype="low",
    analog=False,
    output="sos",
)


# ══════════════════════════════════════════════════════════════════════════════
#  FLASK + SOCKET.IO
# ══════════════════════════════════════════════════════════════════════════════
app = Flask(__name__)
app.config["SECRET_KEY"] = "arcfault-golden-secret"

socketio = SocketIO(
    app,
    async_mode="eventlet",
    cors_allowed_origins="*",
    logger=False,
    engineio_logger=False,
    ping_interval=10,
    ping_timeout=20,
)


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED STATE
# ══════════════════════════════════════════════════════════════════════════════
state_lock = threading.Lock()
shared_state = {
    "current_rms"    : 0.0,
    "ai_status"      : "MENUNGGU...",
    "ai_confidence"  : 0.0,
    "stft_image_b64" : "",
    "serial_ok"      : False,
    "is_paused"      : True,
    "session"        : None,    # dict metadata logger atau None
}

ai_queue: queue.Queue = queue.Queue(maxsize=1)

# Baseline RMS adaptif (thread-safe melalui atomic float update)
_baseline_rms = BASELINE_RMS_AMPS


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL AI
# ══════════════════════════════════════════════════════════════════════════════
def load_model_once() -> Optional[tf.keras.Model]:
    if not os.path.exists(MODEL_PATH):
        print(f"[Model] WARNING File tidak ditemukan: {MODEL_PATH}")
        print("[Model] Server tetap berjalan, tetapi inferensi AI dinonaktifkan.")
        return None
    print("[Model] Memuat ResNet-50 ...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("[Model] OK Model berhasil dimuat.")
        return model
    except Exception as exc:
        print(f"[Model] GAGAL: {exc}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  KONVERSI & FILTER
# ══════════════════════════════════════════════════════════════════════════════
def adc_to_mv(raw: np.ndarray) -> np.ndarray:
    """Konversi nilai ADC 10-bit integer → mV (float32)."""
    return (raw.astype(np.float32) * MV_PER_LSB)


def mv_to_ampere(mv: np.ndarray) -> np.ndarray:
    """Konversi mV → Ampere berdasarkan sensitivitas sensor."""
    return mv / SENSITIVITY_MV_PER_AMP


def apply_butterworth_lpf(signal: np.ndarray) -> np.ndarray:
    return sosfiltfilt(_LPF_SOS, signal).astype(np.float32)


def apply_visual_lpf(signal: np.ndarray) -> np.ndarray:
    return sosfiltfilt(_VIS_LPF_SOS, signal).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
#  BINARY SERIAL READER  ←  INTI PERUBAHAN FASE 2
# ══════════════════════════════════════════════════════════════════════════════

def _scan_for_sync(ser: serial.Serial) -> bool:
    """
    Konsumsi byte satu per satu hingga menemukan header [0xAA][0xBB].

    Cara kerja Sync Pattern:
    ─────────────────────────────────────────────────────────────────────────
    ESP32 membungkus setiap sampel dalam 4 byte: [AA][BB][Hi][Lo].
    Byte Hi maks = 0x03 (ADC 10-bit) → tidak pernah = 0xAA.
    Maka pasangan [AA][BB] hanya muncul di posisi header yang benar.

    Jika koneksi baru dibuka atau ada byte yang hilang akibat USB jitter,
    buffer mungkin berada di tengah paket (byte-shifted). Fungsi ini
    membuang byte satu per satu sampai menemukan [AA][BB], kemudian
    mengembalikan True → pemanggil tahu bahwa byte berikutnya adalah [Hi].

    Dengan teknik ini numpy.frombuffer selalu membaca data yang sejajar,
    sehingga gelombang yang direkonstruksi tidak pernah "cacat/geser".
    ─────────────────────────────────────────────────────────────────────────
    """
    MAX_SCAN = 4096   # Batas scan agar tidak infinite loop saat noise parah
    scanned  = 0
    prev     = None

    while scanned < MAX_SCAN:
        byte = ser.read(1)
        if not byte:
            return False
        val = byte[0]
        if prev == SYNC_BYTE_1 and val == SYNC_BYTE_2:
            return True   # Header ditemukan; posisi sekarang = byte pertama Hi
        prev = val
        scanned += 1

    return False   # Gagal menemukan sync dalam batas scan


def _read_verified_batch(ser: serial.Serial, n_samples: int) -> Optional[np.ndarray]:
    """
    Baca n_samples paket binary [Hi][Lo] setelah sync ditemukan.

    Setiap iterasi:
      1. Baca 2 byte data [Hi][Lo].
      2. Baca 2 byte berikutnya.
         - Jika [AA][BB] → ini header paket berikutnya, data valid.
         - Jika bukan → sinkronisasi hilang, return None.

    Strategi ini memvalidasi setiap paket secara incrementally.
    Untuk kecepatan, semua sampel dikumpulkan dulu lalu di-stack numpy.
    """
    samples = []

    for i in range(n_samples):
        data_bytes = ser.read(2)
        if len(data_bytes) < 2:
            return None

        raw_val = (data_bytes[0] << 8) | data_bytes[1]
        samples.append(raw_val)

        # Baca header paket berikutnya (kecuali paket terakhir dalam batch)
        if i < n_samples - 1:
            header = ser.read(2)
            if len(header) < 2 or header[0] != SYNC_BYTE_1 or header[1] != SYNC_BYTE_2:
                # Header tidak valid → sync hilang
                return None

    return np.array(samples, dtype=np.uint16)


def serial_reader() -> None:
    """
    Greenlet pembaca serial biner.

    Algoritma utama:
      ① Buka port serial (retry otomatis).
      ② Scan header [0xAA][0xBB] pertama kali untuk frame-alignment.
      ③ Baca BATCH_SIZE sampel secara efisien:
           - Kumpulkan raw uint16 dari [Hi][Lo].
           - Konversi massal: ADC → mV → Ampere via numpy (zero Python loop).
      ④ Kirim ke dashboard (raw_batch) dan antrian AI (ai_queue).
      ⑤ Jika sync hilang → scan ulang (tidak perlu reconnect).
    """
    global _baseline_rms

    raw_buffer: list[int]   = []
    ai_buffer : list[float] = []

    while True:
        # ── Buka port ──────────────────────────────────────────────────────
        try:
            ser = serial.Serial(
                port=SERIAL_PORT,
                baudrate=BAUD_RATE,
                timeout=1.0,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            with state_lock:
                shared_state["serial_ok"] = True
            print(f"[Serial] OK Terhubung ke {SERIAL_PORT} @ {BAUD_RATE} baud")
        except serial.SerialException as exc:
            with state_lock:
                shared_state["serial_ok"] = False
            print(f"[Serial] GAGAL: {exc}. Retry dalam 5 detik...")
            eventlet.sleep(5)
            continue

        # ── Cari header awal ────────────────────────────────────────────────
        print("[Serial] Scanning sync header [0xAA][0xBB] ...")
        if not _scan_for_sync(ser):
            print("[Serial] Sync tidak ditemukan. Reconnect...")
            ser.close()
            eventlet.sleep(1)
            continue
        print("[Serial] Sync OK — mulai akuisisi data.")

        try:
            while True:
                # ── Baca satu sampel: [Hi][Lo] lalu header berikutnya ───────
                data_2 = ser.read(2)
                if len(data_2) < 2:
                    eventlet.sleep(0)
                    continue

                adc_raw = (data_2[0] << 8) | data_2[1]

                # Peek 2 byte berikutnya sebagai validasi sync
                next_header = ser.read(2)
                if len(next_header) < 2:
                    eventlet.sleep(0)
                    continue

                if next_header[0] != SYNC_BYTE_1 or next_header[1] != SYNC_BYTE_2:
                    # ── Sync hilang → scan ulang (tanpa reconnect) ──────────
                    print("[Serial] Sync hilang! Re-scanning ...")
                    socketio.emit("terminal_log", {"message": "[Serial] Sync loss — re-aligning..."})
                    ser.read(ser.in_waiting or 64)   # Flush buffer
                    if not _scan_for_sync(ser):
                        break   # Gagal total → tutup & buka ulang
                    continue

                # ── Sampel valid ─────────────────────────────────────────────
                raw_buffer.append(adc_raw)

                # Anti-lag: buang sampel lama jika buffer menumpuk
                if len(raw_buffer) > BUFFER_DROP_THRESHOLD:
                    dropped = len(raw_buffer) - BATCH_SIZE
                    raw_buffer = raw_buffer[-BATCH_SIZE:]
                    print(f"[Anti-Lag] Dropped {dropped} stale samples")

                # ── Dashboard Batch: setiap BATCH_SIZE sampel ────────────────
                if len(raw_buffer) >= BATCH_SIZE:
                    adc_array = np.array(raw_buffer, dtype=np.uint16)
                    raw_buffer.clear()

                    # Konversi massal di numpy — zero Python loop
                    mv_array   = adc_to_mv(adc_array)          # mV
                    amp_array  = mv_to_ampere(mv_array)         # Ampere
                    amp_array -= np.mean(amp_array)             # Hapus DC offset

                    # RMS untuk indikator dashboard
                    rms_lpf = apply_butterworth_lpf(amp_array)
                    rms_val = float(np.sqrt(np.mean(np.square(rms_lpf))))

                    # Visualisasi (low-pass 100 Hz agar gelombang rapi)
                    vis_array = apply_visual_lpf(amp_array)

                    with state_lock:
                        shared_state["current_rms"] = round(rms_val, 4)

                    try:
                        socketio.emit("raw_batch", {"samples": vis_array.tolist()})
                        emit_status_update()
                    except Exception as exc:
                        print(f"[Serial] Emit gagal: {exc}")

                # ── AI Buffer: sliding window ─────────────────────────────────
                # Kirim raw ADC (mV) ke AI buffer; konversi dilakukan di worker
                mv_val = float(adc_raw) * MV_PER_LSB
                ai_buffer.append(mv_val)

                if len(ai_buffer) >= AI_WINDOW:
                    segment = np.array(ai_buffer[:AI_WINDOW], dtype=np.float32)
                    ai_buffer = ai_buffer[AI_STRIDE:]

                    # Cek pause state sebelum enqueue
                    with state_lock:
                        paused = shared_state["is_paused"]

                    if not paused:
                        if ai_queue.full():
                            try:
                                ai_queue.get_nowait()
                            except queue.Empty:
                                pass
                        try:
                            ai_queue.put_nowait(segment)
                        except queue.Full:
                            pass

                eventlet.sleep(0)

        except (serial.SerialException, OSError) as exc:
            print(f"[Serial] Koneksi terputus: {exc}. Reconnect...")
            with state_lock:
                shared_state["serial_ok"] = False
        finally:
            try:
                ser.close()
            except Exception:
                pass
            raw_buffer.clear()
            ai_buffer.clear()
            eventlet.sleep(3)


# ══════════════════════════════════════════════════════════════════════════════
#  GATEKEEPER DINAMIS  ←  ALGORITMA BARU FASE 2
# ══════════════════════════════════════════════════════════════════════════════

def dynamic_gatekeeper(signal_mv: np.ndarray) -> Tuple[bool, float, float]:
    """
    Menentukan apakah sinyal perlu dikirim ke AI atau bisa diabaikan.

    Algoritma:
    ──────────────────────────────────────────────────────────────────────────
    1. Konversi sinyal (mV) → Ampere, hapus DC offset.
    2. Terapkan LPF 800 Hz untuk menghilangkan noise HF sebelum hitung RMS.
    3. Hitung RMS sinyal saat ini.
    4. Hitung delta: selisih relatif terhadap baseline adaptif.
       Δ = |RMS_current - RMS_baseline| / (RMS_baseline + ε)
    5. Update baseline secara EMA (Exponential Moving Average) —
       baseline bergerak lambat sehingga tidak terkontaminasi arcing sesaat.
    6. Jika Δ > DELTA_RMS_THRESHOLD (2%) → kembalikan PASS = True.
       Ini berarti ada deviasi signifikan terhadap kondisi "normal idle".

    Mengapa 2%?
      Arcing menghasilkan distorsi harmonik yang mengubah RMS setidaknya
      beberapa persen dari nilai nominal. Threshold 2% sangat permisif
      (nyaris semua sinyal berbeban lolos) namun tetap menyaring sinyal
      noise murni saat idle tanpa beban.

    Return: (pass_to_ai: bool, current_rms: float, delta_ratio: float)
    ──────────────────────────────────────────────────────────────────────────
    """
    global _baseline_rms

    # Konversi mV → A dan hapus DC offset
    amp = mv_to_ampere(signal_mv.astype(np.float32))
    amp -= np.mean(amp)

    # LPF sebelum RMS
    amp_lpf = apply_butterworth_lpf(amp)

    rms_current = float(np.sqrt(np.mean(np.square(amp_lpf))))

    # Delta relatif terhadap baseline
    delta = abs(rms_current - _baseline_rms) / (_baseline_rms + 1e-9)

    # Update baseline adaptif (EMA) — hanya saat sinyal "tenang"
    # (delta kecil → kondisi normal → baseline boleh diupdate)
    if delta < DELTA_RMS_THRESHOLD:
        _baseline_rms = (
            (1.0 - BASELINE_UPDATE_ALPHA) * _baseline_rms
            + BASELINE_UPDATE_ALPHA * rms_current
        )

    pass_to_ai = delta > DELTA_RMS_THRESHOLD
    return pass_to_ai, rms_current, delta


# ══════════════════════════════════════════════════════════════════════════════
#  SPECTROGRAM
# ══════════════════════════════════════════════════════════════════════════════
def process_signal_to_spectrogram(signal: np.ndarray) -> np.ndarray:
    _, _, sxx = spectrogram(
        x=signal,
        fs=FS,
        window=WINDOW,
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
        nfft=NFFT,
    )

    sxx_db   = 20.0 * np.log10(sxx + 1e-10)
    sxx_db   = np.where(sxx_db < THRESHOLD_DB, -100.0, sxx_db)

    db_min   = float(sxx_db.min())
    db_max   = float(sxx_db.max())
    sxx_norm = (sxx_db - db_min) / (db_max - db_min + 1e-9)
    sxx_u8   = np.clip(sxx_norm * 255.0, 0, 255).astype(np.uint8)

    img_col  = cv2.applyColorMap(sxx_u8, cv2.COLORMAP_JET)
    img_rgb  = cv2.cvtColor(img_col, cv2.COLOR_BGR2RGB)
    img_res  = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return cv2.flip(img_res, 0)


# ══════════════════════════════════════════════════════════════════════════════
#  EMIT HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def emit_status_update() -> None:
    with state_lock:
        snap = dict(shared_state)
    socketio.emit("status_update", {
        "rms"       : snap["current_rms"],
        "ai_status" : snap["ai_status"],
        "ai_confidence": snap["ai_confidence"],
        "serial_ok" : snap["serial_ok"],
    })


def emit_ai_result(status: str, confidence: float, image_b64: str = "",
                   arus: float = 0.0, latency_ms: float = 0.0) -> None:
    socketio.emit("ai_result", {
        "ai_status"      : status,
        "ai_confidence"  : confidence,
        "stft_image_b64" : image_b64,
        "arus"           : round(arus, 4),
        "latency_ms"     : round(latency_ms, 1),
    })


# ══════════════════════════════════════════════════════════════════════════════
#  AI INFERENCE WORKER
# ══════════════════════════════════════════════════════════════════════════════
def ai_inference_worker(model: Optional[tf.keras.Model]) -> None:
    print("[AI Worker] OK Thread inferensi aktif.")

    while True:
        try:
            signal: np.ndarray = ai_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        t_start = time.perf_counter()

        if model is None:
            with state_lock:
                shared_state["ai_status"]      = "MODEL TIDAK TERSEDIA"
                shared_state["ai_confidence"]  = 0.0
                shared_state["stft_image_b64"] = ""
            continue

        try:
            # ── Gatekeeper Dinamis ────────────────────────────────────────
            pass_to_ai, rms_now, delta = dynamic_gatekeeper(signal)

            if not pass_to_ai:
                with state_lock:
                    shared_state["ai_status"]      = "IDLE / NO LOAD"
                    shared_state["ai_confidence"]  = 0.0
                    shared_state["stft_image_b64"] = ""
                latency = (time.perf_counter() - t_start) * 1000.0
                try:
                    emit_ai_result(
                        "IDLE / NO LOAD", 0.0, "",
                        arus=rms_now, latency_ms=latency
                    )
                except Exception:
                    pass
                print(
                    f"[GateKeeper] BLOCK | RMS={rms_now:.4f} A | "
                    f"Δ={delta*100:.3f}% ≤ {DELTA_RMS_THRESHOLD*100:.1f}%"
                )
                continue

            print(
                f"[GateKeeper] PASS  | RMS={rms_now:.4f} A | "
                f"Δ={delta*100:.3f}% > {DELTA_RMS_THRESHOLD*100:.1f}%"
            )

            # ── Pre-processing untuk AI ───────────────────────────────────
            # signal masih dalam mV (raw dari AI buffer); konversi lengkap di sini
            amp_signal  = mv_to_ampere(signal.astype(np.float32))
            amp_signal -= np.mean(amp_signal)
            amp_signal  = apply_butterworth_lpf(amp_signal)

            img_array = process_signal_to_spectrogram(amp_signal)

            # Debug: simpan STFT terakhir ke disk
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            cv2.imwrite("debug_live_stft.png", img_bgr)

            # ── Inferensi ResNet-50 ────────────────────────────────────────
            img_batch = np.expand_dims(img_array.astype(np.float32), axis=0)
            img_batch = tf.keras.applications.resnet50.preprocess_input(img_batch)

            predictions    = model.predict(img_batch, verbose=0)
            probs          = predictions[0].astype(np.float32)
            result_idx     = int(np.argmax(probs))
            max_prob       = float(probs[result_idx])
            confidence_pct = max_prob * 100.0
            final_label    = LABEL_MAP.get(result_idx, "UNKNOWN")

            # ── Encode JPEG → Base64 ───────────────────────────────────────
            ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                raise RuntimeError("cv2.imencode gagal.")
            image_b64 = (
                "data:image/jpeg;base64,"
                + base64.b64encode(buf.tobytes()).decode("utf-8")
            )

            latency = (time.perf_counter() - t_start) * 1000.0

            with state_lock:
                shared_state["ai_status"]      = final_label
                shared_state["ai_confidence"]  = round(confidence_pct, 2)
                shared_state["stft_image_b64"] = image_b64

            print(
                f"[AI Worker] {final_label:9s} | "
                f"conf={confidence_pct:6.2f}% | "
                f"RMS={rms_now:.4f} A | "
                f"Δ={delta*100:.3f}% | "
                f"latency={latency:.1f} ms"
            )

            # Log ke sesi jika aktif
            with state_lock:
                session = shared_state.get("session")
            if session:
                _log_to_session(session, final_label, confidence_pct, rms_now, delta)

            try:
                emit_ai_result(
                    final_label, confidence_pct, image_b64,
                    arus=rms_now, latency_ms=latency
                )
            except Exception as exc:
                print(f"[AI Worker] emit gagal: {exc}")

        except Exception as exc:
            print(f"[AI Worker] Error saat inferensi: {exc}")
            with state_lock:
                shared_state["ai_status"]      = "ERROR"
                shared_state["ai_confidence"]  = 0.0
                shared_state["stft_image_b64"] = ""
            try:
                emit_ai_result("ERROR", 0.0, "")
            except Exception:
                pass


# ══════════════════════════════════════════════════════════════════════════════
#  DATA LOGGER SESSION
# ══════════════════════════════════════════════════════════════════════════════
def _log_to_session(session: dict, label: str, conf: float, rms: float, delta: float) -> None:
    """Append satu baris ke file CSV session."""
    try:
        import csv, datetime
        row = {
            "timestamp" : datetime.datetime.now().isoformat(),
            "beban"     : session.get("beban", ""),
            "thd"       : session.get("thd", ""),
            "gt"        : session.get("ground_truth", ""),
            "prediction": label,
            "confidence": round(conf, 2),
            "rms_a"     : round(rms, 4),
            "delta_pct" : round(delta * 100, 3),
        }
        path = session.get("csv_path", "session_log.csv")
        write_header = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)
    except Exception as exc:
        print(f"[Logger] Gagal menulis CSV: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
#  FLASK ROUTES
# ══════════════════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")


# ══════════════════════════════════════════════════════════════════════════════
#  SOCKET.IO EVENT HANDLERS
# ══════════════════════════════════════════════════════════════════════════════
@socketio.on("connect")
def on_connect():
    with state_lock:
        snap = dict(shared_state)

    socketio.emit("status_update", {
        "rms"          : snap["current_rms"],
        "ai_status"    : snap["ai_status"],
        "ai_confidence": snap["ai_confidence"],
        "serial_ok"    : snap["serial_ok"],
    })

    if snap["stft_image_b64"]:
        socketio.emit("ai_result", {
            "ai_status"      : snap["ai_status"],
            "ai_confidence"  : snap["ai_confidence"],
            "stft_image_b64" : snap["stft_image_b64"],
        })

    # Sinkronkan state pause ke client baru
    socketio.emit("pause_status", {
        "is_paused": snap["is_paused"],
        "message"  : "Terhubung — status sinkronisasi awal.",
    })


@socketio.on("disconnect")
def on_disconnect():
    print("[SocketIO] Client terputus.")


@socketio.on("toggle_pause")
def on_toggle_pause(payload):
    paused = bool(payload.get("paused", True))
    with state_lock:
        shared_state["is_paused"] = paused

    msg = "Inferensi AI dijeda." if paused else "Inferensi AI dimulai."
    socketio.emit("pause_status", {"is_paused": paused, "message": msg})
    socketio.emit("terminal_log", {"message": f"[Control] {msg}"})
    print(f"[Control] {msg}")


@socketio.on("set_session_metadata")
def on_set_session_metadata(payload):
    import datetime
    beban  = str(payload.get("beban", "")).strip()
    thd    = str(payload.get("thd", "")).strip()
    gt     = str(payload.get("ground_truth", "NORMAL")).strip()

    if not beban or not thd:
        socketio.emit("session_ack", {"ok": False, "message": "Beban/THD kosong — sesi tidak dikunci."})
        return

    ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_name = f"log_{beban}_{gt}_{ts}.csv"

    with state_lock:
        shared_state["session"] = {
            "beban"        : beban,
            "thd"          : thd,
            "ground_truth" : gt,
            "csv_path"     : csv_name,
        }

    msg = f"Sesi dikunci: beban={beban}, THD={thd}%, GT={gt}. CSV: {csv_name}"
    socketio.emit("session_ack", {"ok": True, "message": msg})
    socketio.emit("terminal_log", {"message": f"[Logger] {msg}"})
    print(f"[Logger] {msg}")


@socketio.on("clear_session_metadata")
def on_clear_session_metadata():
    with state_lock:
        shared_state["session"] = None
    socketio.emit("session_ack", {"ok": False, "message": "Sesi direset — logging dihentikan."})
    socketio.emit("terminal_log", {"message": "[Logger] Sesi direset."})


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    model = load_model_once()

    ai_thread = threading.Thread(
        target=ai_inference_worker,
        args=(model,),
        daemon=True,
        name="AIInferenceWorker",
    )
    ai_thread.start()
    print("[Main] OK AI Inference Worker thread dimulai.")

    eventlet.spawn(serial_reader)
    print("[Main] OK Serial Reader greenlet dimulai.")

    print("=" * 72)
    print("  Arc Fault Detection Dashboard — Binary Protocol Edition")
    print("  ESP32 : HW Timer 3kHz | Binary [AA][BB][Hi][Lo] | 115200 baud")
    print("  Python: frombuffer deserialize | Sync Scanner | EMA Gatekeeper")
    print(f"  Gatekeeper: ΔΔ={DELTA_RMS_THRESHOLD*100:.0f}% threshold | "
          f"Baseline EMA α={BASELINE_UPDATE_ALPHA}")
    print("  Akses di: http://0.0.0.0:5000")
    print("=" * 72)

    socketio.run(
        app,
        host="0.0.0.0",
        port=5000,
        debug=False,
    )