import eventlet
eventlet.monkey_patch()

import base64
import csv
import datetime
import os
import queue
import statistics
import threading
import warnings
from collections import deque
from typing import Optional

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
#  KONFIGURASI SISTEM (DISESUAIKAN UNTUK JETSON NANO)
# ══════════════════════════════════════════════════════════════════════════════
SERIAL_PORT = os.environ.get("AFCI_SERIAL_PORT", "COM7") 
BAUD_RATE = 250000

BATCH_SIZE = 300
AI_WINDOW = 2048
AI_STRIDE = 1024

MODEL_PATH = os.environ.get("AFCI_MODEL_PATH", "models/ResNet50_ArcFault_V6_1.h5")
SENSITIVITY_MV_PER_AMP = 7.5

# --- HASIL KALIBRASI REGRESI LINEAR (dari grafik CCC) ---
CAL_SLOPE = 0.6132
CAL_INTERCEPT = 0.0032

FS = 3000
WINDOW = "hamming"
NPERSEG = 256
NOVERLAP = 192
NFFT = 1024
IMG_SIZE = 224
THRESHOLD_DB = -45.0

LPF_CUTOFF_HZ = 1400
LPF_ORDER = 4

VIS_LPF_CUTOFF_HZ = 1400
VIS_LPF_ORDER = 4

# --- LAPIS 1: SENSITIVITAS TINGGI (GATEKEEPER) ---
IDLE_STD_THRESHOLD = 0.5       # Diturunkan lagi agar arcing terlemah pun lewat
BASELINE_RMS_AMPS   = 0.7071
DELTA_RMS_THRESHOLD = 0.005      # 0.5% deviasi fluktuasi
BASELINE_UPDATE_ALPHA = 0.001

_baseline_rms = BASELINE_RMS_AMPS
# -------------------------------------------------------------

# --- LAPIS 2 & 3: KEAMANAN TRANSIEN (VOTING & THRESHOLD) ---
CONFIDENCE_THRESHOLD_PERCENT = 50.0  # Abaikan tebakan jika yakin < 50%
VOTING_WINDOW_SIZE = 3               # Simpan 3 tebakan terakhir
REQUIRED_ARCING_VOTES = 2            # Butuh 2 dari 3 frame untuk divonis ARCING
# -------------------------------------------------------------

# === CONFIG DATA LOGGER CSV ===
LOG_DIR = os.environ.get("AFCI_LOG_DIR", "logs/arcing")
os.makedirs(LOG_DIR, exist_ok=True) # Buat folder otomatis jika belum ada
SESSION_TIME = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = os.path.join(LOG_DIR, f"Arcing_Log_{SESSION_TIME}.csv")
arcing_data_buffer = [] # Buffer untuk menampung data arcing (kolom)
# ==============================

LABEL_MAP = {
    0: "ARCING",
    1: "NORMAL",
    2: "SWITCHING",
}

BUFFER_DROP_THRESHOLD = int(BATCH_SIZE * 1.5)


_NYQUIST = 0.5 * FS

_LPF_SOS = butter(
    N=LPF_ORDER,
    Wn=LPF_CUTOFF_HZ / _NYQUIST,
    btype="low",
    analog=False,
    output="sos",
)

AI_LPF_CUTOFF_HZ = 800
AI_LPF_ORDER = 4

_AI_LPF_SOS = butter(
    N=AI_LPF_ORDER,
    Wn=AI_LPF_CUTOFF_HZ / _NYQUIST,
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
AI_LPF_CUTOFF_HZ = 800
AI_LPF_ORDER = 4

_VIS_LPF_SOS = butter(
    N=VIS_LPF_ORDER,
    Wn=VIS_LPF_CUTOFF_HZ / _NYQUIST,
    btype="low",
    analog=False,
    output="sos",
)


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


state_lock = threading.Lock()
shared_state = {
    "current_rms": 0.0,
    "ai_status": "MENUNGGU...",
    "ai_confidence": 0.0,
    "stft_image_b64": "",
    "serial_ok": False,
}

ai_queue: queue.Queue = queue.Queue(maxsize=1)


def load_model_once() -> Optional[tf.keras.Model]:
    if not os.path.exists(MODEL_PATH):
        print(f"[Model] WARNING File tidak ditemukan: {MODEL_PATH}")
        return None

    print("[Model] Memuat ResNet-50...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("[Model] OK Model berhasil dimuat.")
        return model
    except Exception as exc:
        print(f"[Model] GAGAL memuat model: {exc}")
        return None


def mv_to_ampere(mv_value: float) -> float:
    return CAL_SLOPE * mv_value + CAL_INTERCEPT


def apply_butterworth_lpf(signal: np.ndarray) -> np.ndarray:
    return sosfiltfilt(_LPF_SOS, signal).astype(np.float32)

def apply_ai_lpf(signal: np.ndarray) -> np.ndarray:
    return sosfiltfilt(_AI_LPF_SOS, signal).astype(np.float32)

def apply_visual_lpf(signal: np.ndarray) -> np.ndarray:
    return sosfiltfilt(_VIS_LPF_SOS, signal).astype(np.float32)


def process_signal_to_spectrogram(signal: np.ndarray) -> np.ndarray:
    _, _, sxx = spectrogram(
        x=signal,
        fs=FS,
        window=WINDOW,
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
        nfft=NFFT,
    )

    # --- NORMALISASI DINAMIS (TANPA CLAHE) ---
    sxx_db = 20.0 * np.log10(sxx + 1e-10)
    sxx_db = np.where(sxx_db < THRESHOLD_DB, -100.0, sxx_db)

    db_min = float(sxx_db.min())
    db_max = float(sxx_db.max())

    if db_max > db_min:
        sxx_norm = (sxx_db - db_min) / (db_max - db_min)
    else:
        sxx_norm = np.zeros_like(sxx_db)

    sxx_uint8 = np.clip(sxx_norm * 255.0, 0, 255).astype(np.uint8)

    # --- RENDER WARNA JET ---
    img_colored = cv2.applyColorMap(sxx_uint8, cv2.COLORMAP_JET)
    img_rgb = cv2.cvtColor(img_colored, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(
        img_rgb,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )

    return cv2.flip(img_resized, 0)


def emit_status_update() -> None:
    with state_lock:
        snap = dict(shared_state)

    socketio.emit("status_update", {
        "rms": snap["current_rms"],
        "ai_status": snap["ai_status"],
        "ai_confidence": snap["ai_confidence"],
        "serial_ok": snap["serial_ok"],
    })


def emit_ai_result(status: str, confidence: float, image_b64: str = "") -> None:
    socketio.emit("ai_result", {
        "ai_status": status,
        "ai_confidence": confidence,
        "stft_image_b64": image_b64,
    })


# ══════════════════════════════════════════════════════════════════════════════
#  SERIAL READER
# ══════════════════════════════════════════════════════════════════════════════
def serial_reader() -> None:
    raw_buffer: list[float] = []
    ai_buffer: list[float] = []
    residual_bytes = b"" 

    while True:
        try:
            ser = serial.Serial(
                port=SERIAL_PORT,
                baudrate=BAUD_RATE,
                timeout=0.1, 
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            with state_lock:
                shared_state["serial_ok"] = True
        except serial.SerialException:
            with state_lock:
                shared_state["serial_ok"] = False
            eventlet.sleep(5)
            continue

        try:
            while True:
                waiting = ser.in_waiting
                if waiting == 0:
                    eventlet.sleep(0) 
                    continue
                
                chunk = ser.read(waiting)
                raw_data = residual_bytes + chunk
                lines = raw_data.split(b'\n')
                residual_bytes = lines.pop()

                for raw_line in lines:
                    try:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                    except Exception:
                        continue

                    if not line or line.startswith(("RAW:", "RMS:", "Murni", "Kalibrasi")):
                        continue

                    try:
                        mv_value = float(line)
                    except ValueError:
                        continue

                    current_amps = mv_to_ampere(mv_value)
                    raw_buffer.append(current_amps)

                    if len(raw_buffer) > BUFFER_DROP_THRESHOLD:
                        raw_buffer = raw_buffer[-BATCH_SIZE:]

                    if len(raw_buffer) >= BATCH_SIZE:
                        amps_array = np.asarray(raw_buffer, dtype=np.float32)
                        amps_array = amps_array - np.mean(amps_array)

                        rms_array = apply_butterworth_lpf(amps_array)
                        rms_current = float(np.sqrt(np.mean(np.square(rms_array))))

                        vis_array = apply_visual_lpf(amps_array)

                        try:
                            socketio.emit("raw_batch", {"samples": vis_array.tolist()})
                        except Exception:
                            pass

                        with state_lock:
                            shared_state["current_rms"] = round(rms_current, 4)

                        try:
                            emit_status_update()
                        except Exception:
                            pass

                        raw_buffer.clear()

                    ai_buffer.append(mv_value)

                    if len(ai_buffer) >= AI_WINDOW:
                        segment = np.asarray(ai_buffer[:AI_WINDOW], dtype=np.float32)
                        ai_buffer = ai_buffer[AI_STRIDE:]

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

        except (serial.SerialException, OSError):
            with state_lock:
                shared_state["serial_ok"] = False
            try:
                ser.close()
            except Exception:
                pass
            raw_buffer.clear()
            ai_buffer.clear()
            residual_bytes = b""
            eventlet.sleep(3)


def ai_inference_worker(model: Optional[tf.keras.Model]) -> None:
    global _baseline_rms
    print("[AI Worker] OK Thread inferensi aktif.")

    pred_history = deque(maxlen=VOTING_WINDOW_SIZE)

    while True:
        try:
            signal: np.ndarray = ai_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        if model is None:
            continue

        try:
            std_dev = float(np.std(signal))

            # --- SANG PENJAGA GERBANG BEKERJA ---
            amp = mv_to_ampere(signal.astype(np.float32))
            amp -= np.mean(amp)
            rms_now = float(np.sqrt(np.mean(np.square(amp))))
            
            delta = abs(rms_now - _baseline_rms) / (_baseline_rms + 1e-9)

            if std_dev < IDLE_STD_THRESHOLD or delta < DELTA_RMS_THRESHOLD:
                if delta < DELTA_RMS_THRESHOLD:
                    _baseline_rms = (1.0 - BASELINE_UPDATE_ALPHA) * _baseline_rms + BASELINE_UPDATE_ALPHA * rms_now
                
                pred_history.clear() # Reset memori jika stabil
                with state_lock:
                    shared_state["ai_status"] = "IDLE / NO LOAD"
                    shared_state["ai_confidence"] = 0.0
                    shared_state["stft_image_b64"] = ""
                try:
                    emit_ai_result("IDLE / NO LOAD", 0.0, "")
                except Exception:
                    pass
                continue
            
            # --- MENGOLAH GAMBAR (LPF 800Hz sebelum STFT, seperti Program 1) ---
            signal = signal.astype(np.float32)
            signal = signal - np.mean(signal)
            signal = apply_ai_lpf(signal)

            img_array = process_signal_to_spectrogram(signal)

            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            cv2.imwrite("debug_live_stft.png", img_bgr)

            img_batch = np.expand_dims(img_array.astype(np.float32), axis=0)
            img_batch = tf.keras.applications.resnet50.preprocess_input(img_batch)

            predictions = model.predict(img_batch, verbose=0)
            probs = predictions[0].astype(np.float32)

            result_idx = int(np.argmax(probs))
            max_prob = float(probs[result_idx])
            confidence_percent = max_prob * 100.0

            # --- LAPIS 2: CONFIDENCE THRESHOLD 50% ---
            if confidence_percent >= CONFIDENCE_THRESHOLD_PERCENT:
                raw_prediction = LABEL_MAP.get(result_idx, "UNKNOWN")
            else:
                raw_prediction = "NORMAL"  # Ragu-ragu = Tolak (anggap normal)

            # --- LAPIS 3: TRIP COUNTER / VOTING ---
            pred_history.append(raw_prediction)
            
            arcing_count = pred_history.count("ARCING")
            
            # === FAST-TRACK BYPASS UNTUK ARCING PARALEL ===
            # Bypass AKTIF jika: Arcing > 90%, Delta >= 10%, DAN BUKAN frame pertama setelah bangun dari IDLE
            if raw_prediction == "ARCING" and confidence_percent > 90.0 and delta >= 0.10 and len(pred_history) > 1:
                final_label = "ARCING"
                # Penuhi buffer memori agar frame berikutnya tidak mereset alarm
                pred_history.extend(["ARCING", "ARCING"]) 
            # ==============================================
            elif arcing_count >= REQUIRED_ARCING_VOTES:
                final_label = "ARCING"
            elif pred_history.count("SWITCHING") >= REQUIRED_ARCING_VOTES:
                final_label = "SWITCHING"
            else:
                final_label = "NORMAL"

            # === AUTOMATIC DATA LOGGER (Menyimpan 2048 data ke CSV) ===
            if final_label == "ARCING":
                arcing_data_buffer.append(amp.tolist())
                try:
                    with open(LOG_FILE, 'w', newline='') as f:
                        writer = csv.writer(f)
                        # Buat nama header per kolom (Arcing_1, Arcing_2, dst)
                        writer.writerow([f"Arcing_Event_{i+1}" for i in range(len(arcing_data_buffer))])
                        # Zip() akan memutar baris menjadi kolom (Transpose)
                        writer.writerows(zip(*arcing_data_buffer))
                    print(f"[Data Logger] Arcing tersimpan di Kolom {len(arcing_data_buffer)}")
                except Exception as e:
                    print(f"[Data Logger] Gagal menyimpan CSV: {e}")
            # ==========================================================

            # --- RENDER OUTPUT ---
            success, buffer = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            image_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("utf-8") if success else ""

            with state_lock:
                shared_state["ai_status"] = final_label
                shared_state["ai_confidence"] = round(confidence_percent, 2)
                shared_state["stft_image_b64"] = image_b64
                snap = dict(shared_state)

            print(
                f"[AI Worker] Tebakan_Mentah={raw_prediction:9s} | FINAL={final_label:9s} | "
                f"conf={snap['ai_confidence']:6.2f}% | std={std_dev:.3f} | delta={delta*100:.2f}% | mem={list(pred_history)}"
            )

            try:
                emit_ai_result(snap["ai_status"], snap["ai_confidence"], snap["stft_image_b64"])
            except Exception:
                pass

        except Exception as exc:
            print(f"[AI Worker] Error saat inferensi: {exc}")


@app.route("/")
def index():
    return render_template("index.html")

@socketio.on("connect")
def on_connect():
    with state_lock:
        snap = dict(shared_state)
    socketio.emit("status_update", {"rms": snap["current_rms"], "ai_status": snap["ai_status"], "ai_confidence": snap["ai_confidence"], "serial_ok": snap["serial_ok"]})
    if snap["stft_image_b64"]:
        socketio.emit("ai_result", {"ai_status": snap["ai_status"], "ai_confidence": snap["ai_confidence"], "stft_image_b64": snap["stft_image_b64"]})

if __name__ == "__main__":
    model = load_model_once()
    ai_thread = threading.Thread(target=ai_inference_worker, args=(model,), daemon=True, name="AIInferenceWorker")
    ai_thread.start()
    eventlet.spawn(serial_reader)
    print("=" * 72)
    print("  Arc Fault Detection Dashboard - Jetson Nano Linux Optimized")
    print("  Production: High Sensitivity (0.5% Delta) + Bypass Paralel (10% Delta) + Data Logger")
    print("=" * 72)
    socketio.run(app, host="0.0.0.0", port=5000, debug=False)