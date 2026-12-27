"""
=============================================================================
  afci_batch_evaluator_combined.py  (v2 — Excel multi-column support)
  Gabungan Program 1 (interactive_evaluator_final.py) +
             Program 2 (evaluasi_folder_model.py)
=============================================================================
  Fungsi  :
    - Baca semua CSV dan Excel (.xlsx/.xls/.xlsm) dari folder yang dipilih
    - CSV  : 1 file  → 1 window  (kolom sinyal index 1, fallback ke 0)
    - Excel: 1 file  → N window  (setiap kolom numerik = 1 window sinyal)
             • semua sheet dibaca secara berurutan
             • kolom yang seluruhnya NaN / non-numerik diabaikan
    - Jalankan pipeline AI per window:
        Load → Trim/Pad 2048 → Detrend → STFT → ResNet-50
    - Simpan per window:
        • Plot waveform + spectrogram (PNG)
        • Baris di summary_hasil.csv
    - Simpan per kategori beban (100W, 1000W, 1300W):
        • Confusion matrix (PNG)
        • Classification report (TXT)
    - Semua output disimpan di sub-folder otomatis:
        <folder_input>/HASIL_EVALUASI_<timestamp>/

  PIPELINE STFT (identik dengan training V6.1):
    1. scipy.signal.spectrogram (Hamming, nperseg=256, noverlap=192, nfft=1024)
    2. Absolute dB normalization: clip ke [-50 dB, +20 dB] → uint8 [0, 255]
    3. CLAHE (clipLimit=2.0, tileGridSize=(8,8))
    4. cv2.COLORMAP_JET (BGR → RGB)
    5. Resize 224×224
    6. Flip vertikal (frekuensi rendah di bawah)

  CATATAN: TIDAK ADA LPF SEBELUM STFT.
=============================================================================
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tkinter as tk
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter.filedialog import askdirectory
from typing import Iterator

import cv2
import matplotlib
matplotlib.use("Agg")          # non-interactive — aman untuk batch save
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import signal as scipy_signal
from sklearn.metrics import classification_report, confusion_matrix

try:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    import tensorflow as tf
    from tensorflow.keras.applications.resnet50 import preprocess_input
    from tensorflow.keras.models import load_model
except ImportError as e:
    print(f"[FATAL] TensorFlow tidak ditemukan: {e}")
    print("        Jalankan: pip install tensorflow")
    sys.exit(1)

warnings.filterwarnings("ignore")


# ===========================================================================
# KONSTANTA PIPELINE — identik dengan training V6.1
# ===========================================================================

TARGET_FS       = 3000
AI_WINDOW       = 2048
NPERSEG         = 256
NOVERLAP        = 192
NFFT            = 1024
STFT_WINDOW     = "hamming"
THRESHOLD_DB    = -50.0        # floor absolut
MAX_DB          = 20.0         # ceiling absolut
IMG_SIZE        = 224
IDLE_STD_THRESH = 0.1
FUNDAMENTAL_HZ  = 50.0

LABELS      = {0: "ARCING", 1: "NORMAL", 2: "SWITCHING"}
LABEL_ORDER = [0, 1, 2]
LABEL_NAMES = [LABELS[i] for i in LABEL_ORDER]

# Kategori beban dideteksi secara dinamis dari nama file selama proses batch.
# Konstanta ini hanya dipakai sebagai fallback jika tidak ada file ditemukan.
LOAD_CATEGORIES: list[str] = []   # diisi ulang di main() setelah scan file

CLASS_COLORS_LIGHT = {
    "ARCING":    "#CC0000",
    "NORMAL":    "#007700",
    "SWITCHING": "#CC7700",
}

MODEL_PATH = Path(os.environ.get("AFCI_MODEL_PATH", "models/ResNet50_ArcFault_V6_1.h5"))

MODEL_CACHE: dict[str, tf.keras.Model] = {}


# ===========================================================================
# DATACLASS — unit kerja per window
# ===========================================================================

@dataclass
class WindowTask:
    """Satu unit inferensi: 1 kolom sinyal dari 1 file."""
    filepath:      Path
    filename:      str           # nama file saja (untuk display & parsing)
    signal_raw:    np.ndarray    # data mentah sebelum trim/detrend
    source_type:   str           # "CSV" atau "EXCEL"
    sheet_name:    str = ""      # nama sheet (Excel); kosong untuk CSV
    col_index:     int = 0       # indeks kolom dalam sheet (Excel) / 0 untuk CSV
    col_header:    str = ""      # header kolom asli jika ada
    y_true:        int = 1       # ground-truth label
    load_category: str = "UNKNOWN"


# ===========================================================================
# 1. GUI PILIH FOLDER
# ===========================================================================

def select_input_folder_gui() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    folder = askdirectory(
        parent=root,
        title="Pilih folder berisi file CSV / Excel sinyal arus"
    )
    root.destroy()
    return Path(folder) if folder else None


# ===========================================================================
# 2. PARSING NAMA FILE → LABEL & KATEGORI BEBAN
# ===========================================================================

def parse_ground_truth(filename: str) -> int:
    """
    Deteksi label ground-truth dari nama file (case-insensitive).

    Urutan pengecekan (dari yang paling spesifik):
      Kata kunci ARCING   : arc, arcing, arc_fault
      Kata kunci SWITCHING: switching, swtch, switch
      Lainnya             : NORMAL (default)

    Strategi: cek substring di seluruh nama file (bukan hanya prefix),
    sehingga bisa menangani format seperti:
      arc_100W.csv, Arcing_400W.xlsx, arc-fault_1kW.csv,
      Switching_700W.xlsx, swtch_1300W.csv, Normal_400W.xlsx
    """
    import re
    name = filename.lower()
    # Hapus ekstensi agar tidak terpengaruh
    stem = re.sub(r'\.[^.]+$', '', name)

    # Tokenisasi: pisahkan berdasarkan underscore, spasi, tanda hubung
    tokens = re.split(r'[\s_\-\.]+', stem)

    # Pola ARCING — cek token manapun
    arcing_keywords   = {"arc", "arcing", "arcfault", "arc_fault"}
    switching_keywords = {"switching", "switch", "swtch", "sw"}

    for tok in tokens:
        if tok in arcing_keywords:
            return 0   # ARCING
    for tok in tokens:
        if tok in switching_keywords:
            return 2   # SWITCHING

    # Fallback: cek substring (untuk nama tanpa pemisah jelas)
    if any(k in name for k in ("arcing", "arcfault", "arc_fault")):
        return 0
    if any(k in name for k in ("switching", "swtching", "swtch")):
        return 2

    return 1   # NORMAL


def parse_load_category(filename: str) -> str:
    """
    Deteksi kategori beban dari nama file secara dinamis.

    Mencari pola angka diikuti 'W' atau 'w' (misal: 100W, 400W, 700W,
    1000W, 1300W, 1kW, 1.3kW) di mana saja dalam nama file.

    Return: string seperti "400W", "700W", "1000W", "1300W", dsb.
            "UNKNOWN" jika tidak ditemukan.
    """
    import re
    name = filename.lower()

    # Tangani format kW: 1kw → 1000W, 1.3kw → 1300W, 0.4kw → 400W
    kw_match = re.search(r'(\d+(?:\.\d+)?)\s*kw', name)
    if kw_match:
        kw_val = float(kw_match.group(1))
        watt_val = int(round(kw_val * 1000))
        return f"{watt_val}W"

    # Tangani format W langsung: 400w, 1300w, 400 w, dsb.
    w_match = re.search(r'(\d+)\s*w(?:[^a-z]|$)', name)
    if w_match:
        watt_val = int(w_match.group(1))
        return f"{watt_val}W"

    return "UNKNOWN"


# ===========================================================================
# 3A. PEMBACAAN CSV → 1 window
# ===========================================================================

def sniff_csv_format(filepath: Path, nrows: int = 20) -> tuple[str, str]:
    """Deteksi otomatis separator dan decimal CSV."""
    candidates = [(";", ","), (";", "."), (",", "."), (",", ",")]
    best_sep, best_decimal = ";", ","
    best_score = -1.0
    for sep, decimal in candidates:
        try:
            df = pd.read_csv(filepath, sep=sep, decimal=decimal,
                             header=None, engine="python", nrows=nrows)
        except Exception:
            continue
        if df.empty:
            continue
        score = float(df.shape[1])
        for ci in range(df.shape[1]):
            col = df.iloc[:, ci]
            if col.dtype == object:
                col = col.astype(str).str.replace(",", ".", regex=False)
            score += float(pd.to_numeric(col, errors="coerce").notna().mean())
        if score > best_score:
            best_score = score
            best_sep = sep
            best_decimal = decimal
    return best_sep, best_decimal


def _series_to_float32(raw_col: pd.Series, context: str) -> np.ndarray:
    """Konversi Series (mungkin bertipe object/str) ke float32. Raise jika gagal total."""
    if raw_col.dtype == object:
        raw_col = raw_col.astype(str).str.replace(",", ".", regex=False)
    series = pd.to_numeric(raw_col, errors="coerce")
    if series.isna().all():
        raise ValueError(f"{context}: seluruh nilai tidak bisa dikonversi ke angka.")
    n_nan = int(series.isna().sum())
    if n_nan:
        series = series.fillna(0.0)
    result = series.to_numpy(dtype=np.float32)
    if float(np.std(result)) < 1e-6:
        raise ValueError(f"{context}: sinyal flat/nol (std={np.std(result):.2e}).")
    return result


def load_windows_from_csv(filepath: Path) -> list[WindowTask]:
    """
    Baca CSV → 1 WindowTask.
    Kolom sinyal: index 1 jika ada ≥ 2 kolom, else index 0.
    """
    sep, decimal = sniff_csv_format(filepath)
    df: pd.DataFrame | None = None
    last_err: Exception | None = None

    for opts in [{"sep": sep, "decimal": decimal},
                 {"sep": ";", "decimal": ","},
                 {"sep": ",", "decimal": "."}]:
        try:
            candidate = pd.read_csv(filepath, header=None, engine="python", **opts)
            if not candidate.empty:
                df = candidate
                break
        except Exception as e:
            last_err = e

    if df is None:
        raise RuntimeError(f"Gagal membaca CSV '{filepath.name}': {last_err}")

    col_idx = 1 if df.shape[1] >= 2 else 0

    # Coba kolom pilihan; fallback ke kolom lain jika gagal
    for try_col in [col_idx, 0, 1]:
        if try_col >= df.shape[1]:
            continue
        try:
            signal_raw = _series_to_float32(
                df.iloc[:, try_col], f"{filepath.name} col={try_col}"
            )
            return [WindowTask(
                filepath      = filepath,
                filename      = filepath.name,
                signal_raw    = signal_raw,
                source_type   = "CSV",
                col_index     = try_col,
            )]
        except ValueError:
            continue

    raise ValueError(f"Tidak ada kolom numerik valid di CSV: {filepath.name}")


# ===========================================================================
# 3B. PEMBACAAN EXCEL → N window (tiap kolom = 1 window)
# ===========================================================================

def load_windows_from_excel(filepath: Path) -> list[WindowTask]:
    """
    Baca semua sheet Excel.
    Setiap kolom numerik → 1 WindowTask.
    Baris pertama dijadikan header jika bertipe string; jika tidak, header=None.
    """
    tasks: list[WindowTask] = []

    try:
        xls = pd.ExcelFile(filepath, engine="openpyxl")
    except Exception:
        # Fallback untuk .xls lama
        xls = pd.ExcelFile(filepath, engine="xlrd")

    for sheet_name in xls.sheet_names:
        try:
            df_raw = xls.parse(sheet_name, header=None, dtype=object)
        except Exception as e:
            print(f"  [PERINGATAN] Sheet '{sheet_name}' gagal dibaca: {e}")
            continue

        if df_raw.empty:
            continue

        # Deteksi header: baris pertama dianggap header jika semua isinya string
        first_row = df_raw.iloc[0]
        has_header = all(isinstance(v, str) for v in first_row if pd.notna(v))

        if has_header:
            headers = [str(v) if pd.notna(v) else f"Col_{ci}"
                       for ci, v in enumerate(first_row)]
            df_data = df_raw.iloc[1:].reset_index(drop=True)
        else:
            headers = [f"Col_{ci}" for ci in range(df_raw.shape[1])]
            df_data = df_raw.reset_index(drop=True)

        for ci, header in enumerate(headers):
            col_series = df_data.iloc[:, ci]
            try:
                signal_raw = _series_to_float32(
                    col_series,
                    f"{filepath.name} sheet='{sheet_name}' col={ci} ('{header}')"
                )
            except ValueError as e:
                # Kolom kosong / non-numerik / flat → skip tanpa ribut
                continue

            tasks.append(WindowTask(
                filepath      = filepath,
                filename      = filepath.name,
                signal_raw    = signal_raw,
                source_type   = "EXCEL",
                sheet_name    = sheet_name,
                col_index     = ci,
                col_header    = header,
            ))

    return tasks


# ===========================================================================
# 3C. DISPATCHER — pilih reader berdasarkan ekstensi
# ===========================================================================

def load_windows_from_file(filepath: Path) -> list[WindowTask]:
    """Return list WindowTask dari satu file (CSV atau Excel)."""
    ext = filepath.suffix.lower()
    if ext == ".csv":
        return load_windows_from_csv(filepath)
    if ext in {".xlsx", ".xls", ".xlsm"}:
        return load_windows_from_excel(filepath)
    raise ValueError(f"Format tidak didukung: {ext}")


# ===========================================================================
# 4. PREPROCESSING — identik dengan training Pipeline V6.1
# ===========================================================================

def trim_or_pad(signal_data: np.ndarray, n: int = AI_WINDOW) -> np.ndarray:
    """Potong atau zero-pad ke tepat n sampel (identik enforce_length() training)."""
    total = len(signal_data)
    if total >= n:
        return signal_data[:n].astype(np.float32)
    padded = np.zeros(n, dtype=np.float32)
    padded[:total] = signal_data
    return padded


def detrend_signal(signal_data: np.ndarray) -> tuple[np.ndarray, float]:
    """Kurangi mean DC. Return (sinyal_detrend, mean_value)."""
    mean_val = float(np.mean(signal_data))
    return (signal_data - mean_val).astype(np.float32), mean_val


def signal_to_spectrogram_rgb(signal_data: np.ndarray, fs: float = TARGET_FS) -> np.ndarray:
    """
    Pipeline STFT → RGB (identik training V6.1 + Program 1):
      1. scipy.signal.spectrogram (Hamming)
      2. Absolute dB: clip [-50, +20] → uint8
      3. CLAHE (clipLimit=2.0, tileGridSize=(8,8))
      4. COLORMAP_JET BGR→RGB
      5. Resize 224×224
      6. Flip vertikal (frekuensi rendah di bawah)
    """
    _, _, Sxx = scipy_signal.spectrogram(
        x=signal_data, fs=fs,
        window=STFT_WINDOW, nperseg=NPERSEG, noverlap=NOVERLAP, nfft=NFFT,
    )
    Sxx_dB   = np.clip(20.0 * np.log10(Sxx + 1e-10), THRESHOLD_DB, MAX_DB)
    Sxx_norm = (Sxx_dB - THRESHOLD_DB) / (MAX_DB - THRESHOLD_DB)
    Sxx_u8   = np.clip(Sxx_norm * 255.0, 0, 255).astype(np.uint8)

    clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    Sxx_u8 = clahe.apply(Sxx_u8)

    img_bgr = cv2.applyColorMap(Sxx_u8, cv2.COLORMAP_JET)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return cv2.flip(img_rgb, 0)


# ===========================================================================
# 5. FITUR FISIKA
# ===========================================================================

def extract_arc_features(signal_data: np.ndarray, fs: float = TARGET_FS) -> dict:
    signal_data = signal_data - float(np.mean(signal_data))
    n = len(signal_data)
    if n == 0:
        return {k: 0.0 for k in ("fundamental_amp", "thd_ratio", "shoulder_ratio",
                                   "fundamental_bin", "fundamental_freq")}

    spectrum = np.abs(np.fft.rfft(signal_data)) * (2.0 / n)
    freqs    = np.fft.rfftfreq(n, d=1.0 / fs)

    fund_bin = max(1, min(int(round(FUNDAMENTAL_HZ * n / fs)), len(spectrum) - 1))
    fund_amp = float(spectrum[fund_bin])
    eps      = 1e-12

    harmonic_bins = []
    k = 2
    while k * fund_bin < len(spectrum):
        harmonic_bins.append(k * fund_bin)
        k += 1

    harmonic_energy = float(np.sum(np.square(spectrum[harmonic_bins]))) if harmonic_bins else 0.0
    thd_ratio       = float(np.sqrt(harmonic_energy) / max(fund_amp, eps))

    exact_bins = {fund_bin, *harmonic_bins}
    shoulder_mask = spectrum >= 0.05 * fund_amp
    shoulder_mask[0] = False
    for b in exact_bins:
        if 0 <= b < len(shoulder_mask):
            shoulder_mask[b] = False
    shoulder_ratio = float(np.sqrt(np.sum(np.square(spectrum[shoulder_mask]))) / max(fund_amp, eps))

    return {
        "fundamental_amp":  fund_amp,
        "thd_ratio":        thd_ratio,
        "shoulder_ratio":   shoulder_ratio,
        "fundamental_bin":  float(fund_bin),
        "fundamental_freq": float(freqs[fund_bin]),
    }


# ===========================================================================
# 6. MODEL & INFERENSI
# ===========================================================================

def load_model_once(model_path: Path) -> tf.keras.Model:
    cache_key = str(model_path.resolve())
    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]
    if not model_path.exists():
        raise FileNotFoundError(f"File model tidak ditemukan:\n  {model_path}")
    print(f"\n[MODEL] Memuat dari: {model_path}")
    model = load_model(str(model_path), compile=False)
    print(f"[MODEL] Siap. Input: {model.input_shape} | Output: {model.output_shape}")
    MODEL_CACHE[cache_key] = model
    return model


def run_inference(model: tf.keras.Model, img_rgb: np.ndarray) -> tuple[int, np.ndarray]:
    img_pp = preprocess_input(img_rgb.astype(np.float32))
    batch  = np.expand_dims(img_pp, axis=0)
    probs  = model.predict(batch, verbose=0)[0]
    return int(np.argmax(probs)), probs


# ===========================================================================
# 7. PLOT PER WINDOW — tampilan Program 1 + info kolom Excel
# ===========================================================================

def _make_window_display_label(task: WindowTask) -> str:
    """Buat label sumber data untuk judul plot."""
    if task.source_type == "EXCEL":
        hdr = f" '{task.col_header}'" if task.col_header else ""
        return (
            f"{task.filename}  |  Sheet: {task.sheet_name}"
            f"  |  Kolom #{task.col_index}{hdr}"
        )
    return task.filename


def save_waveform_spectrogram_plot(
    task:             WindowTask,
    signal_detrended: np.ndarray,
    spectrogram_rgb:  np.ndarray,
    probs:            np.ndarray,
    features:         dict,
    output_path:      Path,
) -> None:
    """Simpan figure 2-panel (waveform + spectrogram) + bar probabilitas."""
    pred_idx   = int(np.argmax(probs))
    pred_label = LABELS.get(pred_idx, f"KELAS-{pred_idx}")
    confidence = float(probs[pred_idx]) * 100.0
    y_true_label = LABELS[task.y_true]
    is_correct   = (pred_idx == task.y_true)
    result_tag   = "✓ BENAR" if is_correct else "✗ SALAH"
    title_color  = CLASS_COLORS_LIGHT.get(pred_label, "#000000")

    display_label = _make_window_display_label(task)
    time_axis = np.arange(len(signal_detrended), dtype=np.float32) / TARGET_FS

    fig = plt.figure(figsize=(12, 7), facecolor="#FFFFFF")
    fig.suptitle(
        f"{display_label}\n"
        f"Ground Truth: {y_true_label}  |  Prediksi: {pred_label} ({confidence:.1f}%)  [{result_tag}]\n"
        f"Fundamental={features['fundamental_amp']:.4g} A @ {features['fundamental_freq']:.1f} Hz  |  "
        f"THD={features['thd_ratio']:.4f}  |  Shoulder={features['shoulder_ratio']:.4f}",
        color=title_color, fontsize=10, fontweight="bold", y=0.99,
    )

    gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.48)

    # ── Waveform ──────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(time_axis, signal_detrended, color="#000000", linewidth=0.6)
    ax1.set_title("Waveform (setelah detrend)", color="#333333", fontsize=9)
    ax1.set_xlabel("Waktu (s)", color="#333333", fontsize=8)
    ax1.set_ylabel("Amplitudo (A)", color="#333333", fontsize=8)
    ax1.tick_params(colors="#333333", labelsize=7)
    ax1.set_facecolor("#FFFFFF")
    for sp in ax1.spines.values():
        sp.set_edgecolor("#CCCCCC")

    # ── Spectrogram ───────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.imshow(spectrogram_rgb, aspect="auto", origin="upper")
    ax2.set_title(
        "STFT Spectrogram — JET Colormap (abs dB + CLAHE, identik training V6.1)",
        color="#333333", fontsize=9,
    )
    ax2.set_xlabel("Waktu (bin)", color="#333333", fontsize=8)
    ax2.set_ylabel("Frekuensi (Hz)", color="#333333", fontsize=8)

    nyquist        = TARGET_FS / 2.0
    freq_ticks_hz  = [0, 100, 300, 500, 750, 1000, 1500]
    freq_ticks_pix = [(nyquist - f) / nyquist * (IMG_SIZE - 1) for f in freq_ticks_hz]
    ax2.set_yticks(freq_ticks_pix)
    ax2.set_yticklabels([str(f) for f in freq_ticks_hz], fontsize=7)
    ax2.tick_params(colors="#333333", labelsize=7)
    ax2.set_facecolor("#FFFFFF")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#CCCCCC")

    # ── Bar probabilitas ──────────────────────────────────────────────────
    ax_bar = fig.add_axes([0.76, 0.08, 0.20, 0.22])
    bar_colors = [CLASS_COLORS_LIGHT.get(LABELS[i], "#888888") for i in LABEL_ORDER]
    ax_bar.barh(
        LABEL_NAMES,
        [float(probs[i]) * 100.0 for i in LABEL_ORDER],
        color=bar_colors, edgecolor="#999999", linewidth=0.5,
    )
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xlabel("Prob (%)", fontsize=7, color="#333333")
    ax_bar.set_title("Confidence", fontsize=7, color="#333333")
    ax_bar.tick_params(labelsize=6, colors="#333333")
    ax_bar.set_facecolor("#F9F9F9")

    plt.savefig(str(output_path), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# 8. CONFUSION MATRIX & CLASSIFICATION REPORT
# ===========================================================================

def save_confusion_matrix(
    y_true: list[int], y_pred: list[int],
    category: str, output_dir: Path,
) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix — Beban {category}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = output_dir / f"CM_{category}.png"
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return out


def save_classification_report(
    y_true: list[int], y_pred: list[int],
    category: str, output_dir: Path, total_windows: int,
) -> Path:
    report = classification_report(
        y_true, y_pred,
        labels=LABEL_ORDER, target_names=LABEL_NAMES,
        digits=4, zero_division=0,
    )
    out = output_dir / f"REPORT_{category}.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"AFCI Batch Evaluator — Beban {category}\n")
        f.write(f"Total window dievaluasi: {len(y_true)} / {total_windows}\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
    return out


def save_global_confusion_matrix(
    y_true: list[int], y_pred: list[int], output_dir: Path,
) -> Path | None:
    if not y_true:
        return None
    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix — SEMUA BEBAN GABUNGAN", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = output_dir / "CM_GABUNGAN.png"
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return out


# ===========================================================================
# 9. PROSES SATU WINDOW (inti inferensi)
# ===========================================================================

def process_window(
    model:        tf.keras.Model,
    task:         WindowTask,
    plots_dir:    Path | None,
    summary_rows: list[dict],
    results:      dict,
    y_true_global: list[int],
    y_pred_global: list[int],
    processed_ref: list[int],   # mutable counter [count]
) -> None:
    """
    Proses satu WindowTask:
      trim/pad → detrend → STFT → ResNet-50 → simpan plot → akumulasi.
    """
    signal_trimmed          = trim_or_pad(task.signal_raw, AI_WINDOW)
    signal_detrended, _mean = detrend_signal(signal_trimmed)

    std_val = float(np.std(signal_detrended))
    if std_val < IDLE_STD_THRESH:
        print(f"           [PERINGATAN] Sinyal idle (std={std_val:.5f}).")

    features        = extract_arc_features(signal_detrended, TARGET_FS)
    spectrogram_rgb = signal_to_spectrogram_rgb(signal_detrended, TARGET_FS)

    y_pred, probs  = run_inference(model, spectrogram_rgb)
    pred_label     = LABELS[y_pred]
    confidence_pct = float(probs[y_pred]) * 100.0
    is_correct     = (y_pred == task.y_true)
    result_tag     = "✓" if is_correct else "✗"

    cat = task.load_category
    col_info = (
        f"sheet={task.sheet_name} col={task.col_index}"
        if task.source_type == "EXCEL"
        else "—"
    )
    print(
        f"           Prediksi: {pred_label} ({confidence_pct:.2f}%)  {result_tag}"
        f"  |  THD={features['thd_ratio']:.4f}"
        + (f"  [{col_info}]" if task.source_type == "EXCEL" else "")
    )

    # Akumulasi metrik
    results[cat]["y_true"].append(task.y_true)
    results[cat]["y_pred"].append(y_pred)
    y_true_global.append(task.y_true)
    y_pred_global.append(y_pred)
    processed_ref[0] += 1

    # Simpan plot
    if plots_dir is not None:
        sub = plots_dir / cat / ("BENAR" if is_correct else "SALAH")
        sub.mkdir(parents=True, exist_ok=True)

        stem = task.filepath.stem[:50]
        if task.source_type == "EXCEL":
            col_tag = f"_sh{task.sheet_name[:10]}_c{task.col_index}"
        else:
            col_tag = ""
        plot_name = f"{stem}{col_tag}_{pred_label}_{confidence_pct:.0f}pct.png"
        # Sanitasi karakter ilegal pada nama file Windows
        for ch in r'\/:*?"<>|':
            plot_name = plot_name.replace(ch, "_")
        plot_out = sub / plot_name

        save_waveform_spectrogram_plot(
            task             = task,
            signal_detrended = signal_detrended,
            spectrogram_rgb  = spectrogram_rgb,
            probs            = probs,
            features         = features,
            output_path      = plot_out,
        )
        print(f"           Plot  : {plot_out.relative_to(plots_dir.parent)}")

    summary_rows.append({
        "file":          task.filename,
        "source_type":   task.source_type,
        "sheet":         task.sheet_name,
        "col_index":     task.col_index,
        "col_header":    task.col_header,
        "load":          cat,
        "ground_truth":  LABELS[task.y_true],
        "predicted":     pred_label,
        "confidence_%":  f"{confidence_pct:.2f}",
        "correct":       "YA" if is_correct else "TIDAK",
        "status":        "OK",
    })


# ===========================================================================
# 10. PROGRAM UTAMA
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "afci_batch_evaluator_combined.py (v2)\n"
            "Batch evaluator AFCI ResNet-50: CSV (1 window) + "
            "Excel (tiap kolom = 1 window)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_folder", nargs="?", default=None,
        help="Path folder. Kosong → GUI picker.",
    )
    parser.add_argument(
        "--model", default=MODEL_PATH,
        help=f"Path model .h5. Default: {MODEL_PATH}",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Lewati penyimpanan plot per window (lebih cepat untuk dataset besar).",
    )
    args = parser.parse_args()

    # ── 10.1 Folder input ────────────────────────────────────────────────
    if args.input_folder:
        input_folder = Path(args.input_folder)
    else:
        print("[INFO] Membuka GUI pilih folder...")
        input_folder = select_input_folder_gui()
        if not input_folder:
            print("[INFO] Tidak ada folder dipilih. Program selesai.")
            sys.exit(0)

    if not input_folder.exists() or not input_folder.is_dir():
        print(f"[FATAL] Folder tidak valid: {input_folder}")
        sys.exit(1)

    # ── 10.2 Folder output otomatis ──────────────────────────────────────
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = input_folder / f"HASIL_EVALUASI_{timestamp}"
    plots_dir  = output_dir / "plots" if not args.no_plot else None
    output_dir.mkdir(parents=True, exist_ok=True)
    if plots_dir:
        plots_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 78)
    print("afci_batch_evaluator_combined.py  v2 — CSV + Excel multi-column")
    print("Pipeline : Load → Trim 2048 → Detrend → STFT → ResNet-50")
    print("STFT     : Absolute dB [-50, +20] + CLAHE 2.0 (identik training V6.1)")
    print("Excel    : setiap kolom numerik = 1 window inferensi")
    print("PERINGATAN: TIDAK ADA LPF SEBELUM STFT")
    print("=" * 78)
    print(f"Folder input  : {input_folder}")
    print(f"Folder output : {output_dir}")
    print(f"Model         : {args.model}")
    print(f"Simpan plot   : {'TIDAK (--no-plot)' if args.no_plot else 'YA'}")

    # ── 10.3 Load model ──────────────────────────────────────────────────
    try:
        model = load_model_once(Path(args.model))
    except Exception as e:
        print(f"\n[FATAL] Gagal memuat model: {e}")
        sys.exit(1)

    # ── 10.4 Cari semua file CSV + Excel ─────────────────────────────────
    SUPPORTED_EXT = {".csv", ".xlsx", ".xls", ".xlsm"}
    all_files: list[Path] = sorted(
        [p for p in input_folder.rglob("*")
         if p.suffix.lower() in SUPPORTED_EXT
         and not p.name.startswith("~")          # skip temp Excel files
         and output_dir not in p.parents],       # skip output folder sendiri
        key=lambda p: (p.suffix.lower(), str(p).lower()),
    )

    total_files = len(all_files)
    if total_files == 0:
        print(f"\n[FATAL] Tidak ada file CSV/Excel di folder: {input_folder}")
        sys.exit(1)

    # Count per tipe untuk info awal
    n_csv   = sum(1 for p in all_files if p.suffix.lower() == ".csv")
    n_excel = total_files - n_csv
    print(f"\n[INFO] File ditemukan: {total_files} total  ({n_csv} CSV, {n_excel} Excel)")

    # ── 10.5 Scan awal — kumpulkan semua kategori beban yang ada di folder ──
    #   Lakukan pre-scan nama file untuk tahu beban apa saja yang ada,
    #   agar results dict bisa dibuat sebelum loop utama.
    detected_categories: list[str] = []
    for fp in all_files:
        cat = parse_load_category(fp.name)
        if cat != "UNKNOWN" and cat not in detected_categories:
            detected_categories.append(cat)

    # Urutkan secara numerik (100W < 400W < 700W < 1000W < 1300W, dll.)
    def _watt_sort_key(s: str) -> int:
        import re
        m = re.search(r'(\d+)', s)
        return int(m.group(1)) if m else 0

    detected_categories.sort(key=_watt_sort_key)

    if detected_categories:
        print(f"[INFO] Kategori beban terdeteksi: {', '.join(detected_categories)}")
    else:
        print("[PERINGATAN] Tidak ada kategori beban terdeteksi dari nama file.")
        print("             Semua file akan ditandai UNKNOWN dan tidak dievaluasi.")

    # ── 10.6 Struktur akumulasi (dinamis sesuai beban yang ada) ──────────
    results: dict[str, dict[str, list[int]]] = {
        cat: {"y_true": [], "y_pred": []} for cat in detected_categories
    }
    y_true_global: list[int] = []
    y_pred_global: list[int] = []
    summary_rows:  list[dict] = []

    total_windows = 0
    processed_ref = [0]
    skip_unknown  = 0
    skip_error    = 0

    SUMMARY_FIELDS = [
        "file", "source_type", "sheet", "col_index", "col_header",
        "load", "ground_truth", "predicted", "confidence_%", "correct", "status",
    ]

    # ── 10.7 Loop per file → per window ──────────────────────────────────
    for file_idx, filepath in enumerate(all_files, start=1):
        src_type = "EXCEL" if filepath.suffix.lower() != ".csv" else "CSV"
        print(f"\n[{file_idx:>4}/{total_files}] [{src_type}] {filepath.name}")

        y_true        = parse_ground_truth(filepath.name)
        load_category = parse_load_category(filepath.name)
        y_true_label  = LABELS[y_true]
        print(f"         Ground Truth: {y_true_label}  |  Beban: {load_category}")

        # Baca window(s)
        try:
            tasks = load_windows_from_file(filepath)
        except Exception as e:
            skip_error += 1
            print(f"         [ERROR] Gagal baca file: {e}")
            summary_rows.append({
                "file": filepath.name, "source_type": src_type,
                "sheet": "", "col_index": "", "col_header": "",
                "load": load_category, "ground_truth": y_true_label,
                "predicted": "—", "confidence_%": "—",
                "correct": "—", "status": f"ERROR_READ: {e}",
            })
            continue

        if not tasks:
            skip_error += 1
            print("         [SKIP] Tidak ada kolom numerik valid.")
            continue

        n_windows = len(tasks)
        total_windows += n_windows

        if src_type == "EXCEL":
            print(f"         Window ditemukan: {n_windows} kolom")

        for t in tasks:
            t.y_true        = y_true
            t.load_category = load_category

        if load_category == "UNKNOWN":
            skip_unknown += n_windows
            print(f"         [SKIP] Beban UNKNOWN — {n_windows} window dilewati.")
            for t in tasks:
                summary_rows.append({
                    "file": t.filename, "source_type": t.source_type,
                    "sheet": t.sheet_name, "col_index": t.col_index,
                    "col_header": t.col_header, "load": load_category,
                    "ground_truth": y_true_label, "predicted": "—",
                    "confidence_%": "—", "correct": "—",
                    "status": "SKIP_UNKNOWN",
                })
            continue

        # Pastikan kategori ada di results (defensive — seharusnya sudah ada dari pre-scan)
        if load_category not in results:
            results[load_category] = {"y_true": [], "y_pred": []}
            detected_categories.append(load_category)
            detected_categories.sort(key=_watt_sort_key)

        # Proses tiap window
        for win_idx, task in enumerate(tasks, start=1):
            if src_type == "EXCEL":
                hdr = f" ('{task.col_header}')" if task.col_header else ""
                print(
                    f"         Window [{win_idx:>3}/{n_windows}]  "
                    f"Sheet: {task.sheet_name}  |  Kolom #{task.col_index}{hdr}"
                )

            try:
                process_window(
                    model         = model,
                    task          = task,
                    plots_dir     = plots_dir,
                    summary_rows  = summary_rows,
                    results       = results,
                    y_true_global = y_true_global,
                    y_pred_global = y_pred_global,
                    processed_ref = processed_ref,
                )
            except Exception as e:
                skip_error += 1
                print(f"           [ERROR] {e}")
                summary_rows.append({
                    "file": task.filename, "source_type": task.source_type,
                    "sheet": task.sheet_name, "col_index": task.col_index,
                    "col_header": task.col_header, "load": load_category,
                    "ground_truth": y_true_label, "predicted": "—",
                    "confidence_%": "—", "correct": "—",
                    "status": f"ERROR_PROC: {e}",
                })

    # ── 10.8 Simpan summary CSV ───────────────────────────────────────────
    summary_csv = output_dir / "summary_hasil.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n[OK] Summary CSV disimpan: {summary_csv}")

    # ── 10.9 Laporan per beban ────────────────────────────────────────────
    print()
    print("=" * 78)
    print("LAPORAN PER KATEGORI BEBAN")
    print("=" * 78)

    for category in detected_categories:
        yt = results[category]["y_true"]
        yp = results[category]["y_pred"]
        if not yt:
            print(f"\n[INFO] Beban {category}: tidak ada data evaluasi.")
            continue

        acc = sum(a == b for a, b in zip(yt, yp)) / len(yt) * 100.0
        print(f"\n{'─'*72}")
        print(f"BEBAN {category}  |  {len(yt)} window  |  Accuracy: {acc:.2f}%")
        print('─' * 72)
        print(classification_report(
            yt, yp, labels=LABEL_ORDER, target_names=LABEL_NAMES,
            digits=4, zero_division=0,
        ))

        cm_path = save_confusion_matrix(yt, yp, category, output_dir)
        rp_path = save_classification_report(yt, yp, category, output_dir, total_windows)
        print(f"[OK] CM     : {cm_path.name}")
        print(f"[OK] Report : {rp_path.name}")

    # ── 10.10 Confusion matrix gabungan ──────────────────────────────────
    if y_true_global:
        global_acc = (
            sum(a == b for a, b in zip(y_true_global, y_pred_global))
            / len(y_true_global) * 100.0
        )
        print(f"\n{'─'*72}")
        print(f"SEMUA GABUNGAN  |  {len(y_true_global)} window  |  Accuracy: {global_acc:.2f}%")
        print('─' * 72)
        print(classification_report(
            y_true_global, y_pred_global,
            labels=LABEL_ORDER, target_names=LABEL_NAMES,
            digits=4, zero_division=0,
        ))
        gpath = save_global_confusion_matrix(y_true_global, y_pred_global, output_dir)
        if gpath:
            print(f"[OK] CM Gabungan : {gpath.name}")

    # ── 10.11 Ringkasan akhir ─────────────────────────────────────────────
    print()
    print("=" * 78)
    print("RINGKASAN AKHIR")
    print("=" * 78)
    print(f"File ditemukan               : {total_files}  ({n_csv} CSV, {n_excel} Excel)")
    print(f"Total window diproses        : {total_windows}")
    print(f"Berhasil dievaluasi          : {processed_ref[0]}")
    print(f"Dilewati (beban UNKNOWN)     : {skip_unknown}")
    print(f"Dilewati (error)             : {skip_error}")
    if detected_categories:
        for cat in detected_categories:
            n = len(results[cat]["y_true"])
            c = sum(a == b for a, b in zip(results[cat]["y_true"], results[cat]["y_pred"]))
            if n:
                print(f"  {cat:<6} — {n:>4} window | Benar: {c:>4} | Accuracy: {c/n*100:.2f}%")
            else:
                print(f"  {cat:<6} — tidak ada data evaluasi")
    else:
        print("  (tidak ada beban yang terdeteksi)")
    print(f"\nSemua output tersimpan di:\n  {output_dir}")
    print("\n[SELESAI]")


if __name__ == "__main__":
    main()