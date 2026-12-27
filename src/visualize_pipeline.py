"""
=============================================================================
  empirical_pipeline_visualizer.py
  Publication-Ready 3x3 Signal Transformation Pipeline Figure (AFCI)
=============================================================================

  Menghasilkan figure akademis 300 DPI yang memvisualisasikan pipeline
  sinyal Arc Fault Detection Anda secara empiris, menggunakan data Excel/CSV
  Anda sendiri.

  LAYOUT (3x3 Grid):
      Kolom 1 = NORMAL      | Kolom 2 = SWITCHING   | Kolom 3 = ARCING
      Baris 1 = Raw AC Current Signal (Time-Domain)
      Baris 2 = Filtered Signal setelah 800 Hz Butterworth LPF (Order 8)
                [ILUSTRATIF SAJA -- lihat catatan SPECTROGRAM_INPUT_SIGNAL]
      Baris 3 = Model-Exact Spectrogram Image, PIKSEL-PER-PIKSEL identik
                dengan citra yang benar-benar dikonsumsi ResNet-50 Anda:
                STFT -> clip dB[-50,+20] -> kuantisasi uint8 ->
                CLAHE(clipLimit=2.0, tileGridSize=8x8) -> cv2.COLORMAP_JET ->
                BGR2RGB -> resize 224x224 -> flip vertikal.
                TIDAK LAGI memakai ax.pcolormesh() dengan nilai dB mentah,
                karena itu tidak merepresentasikan apa yang dilihat model.

  DATA INGESTION (identik dengan AFCI_Pipeline.py):
      Segera setelah kolom arus dibaca dari Excel/CSV, sinyal di-crop/pad
      ke AI_WINDOW_SIZE (2048 sampel tetap) lalu di-DC-detrend
      (signal -= mean(signal)). Ini diterapkan SATU KALI di titik masuk
      (get_condition_signal), sehingga Baris 1, 2, DAN 3 -- termasuk citra
      yang masuk ke signal_to_spectrogram_image() -- semuanya berasal dari
      window 2048-sampel yang identik. Tanpa ini, plot time-domain tampak
      sebagai blok warna padat (offset DC + panjang sampel tak terbatas),
      dan spektrogram Baris 3 akan diam-diam dihitung dari window yang
      berbeda dari yang benar-benar dilihat model saat training/serving.

  CARA MEMILIH FILE (2 opsi):
      1) Isi variabel EXCEL_NORMAL / EXCEL_SWITCHING / EXCEL_ARCING di bawah
         dengan path file Anda -> program akan langsung memakainya.
      2) Biarkan None -> program akan membuka GUI file picker (persis seperti
         interactive_evaluator_final.py) untuk masing-masing kondisi.

  Setelah file dipilih, Anda akan diminta memilih sheet (jika Excel),
  jumlah baris header yang di-skip, dan indeks kolom data arus -- sama
  seperti alur pada interactive_evaluator_final.py.
=============================================================================
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

try:
    import tkinter as tk
    from tkinter.filedialog import askopenfilename
    _TKINTER_AVAILABLE = True
except Exception:
    _TKINTER_AVAILABLE = False

import cv2
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal

try:
    import matplotlib
    matplotlib.use("TkAgg")
except Exception as backend_error:
    print(f"[PERINGATAN] Backend TkAgg gagal dipakai: {backend_error}")
    print("             Matplotlib akan memakai backend default yang tersedia.")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# =============================================================================
# 1. KONFIGURASI SISTEM (identik dengan pipeline AFCI Anda)
# =============================================================================
FS = 3000                      # Hz - sampling rate sistem
AI_WINDOW_SIZE = 2048          # Sampel - panjang window tetap yang dikonsumsi model
                                # (crop/pad + DC detrend), identik dengan AFCI_Pipeline.py
LPF_ORDER = 8                  # Order Butterworth LPF
LPF_CUTOFF = 800.0             # Hz - cutoff frequency
NPERSEG = 256
NOVERLAP = 192
NFFT = 1024
STFT_WINDOW = "hamming"
DB_MIN = -50.0                 # dB floor untuk normalisasi spektrogram
DB_MAX = 20.0                  # dB ceiling untuk normalisasi spektrogram
CMAP = "jet"                   # dipakai utk legend kualitatif Matplotlib saja;
                                # citra Baris 3 sendiri diwarnai oleh
                                # cv2.COLORMAP_JET di dalam signal_to_spectrogram_image()

OUTPUT_FILENAME = "Empirical_Pipeline_IEEE.png"
FIGURE_DPI = 300

# IEEE time-domain display window: 0.1 s = 5 cycles of the 50 Hz fundamental.
# Prevents the 3000 Hz raw signal from rendering as a solid block of color.
ZOOM_WINDOW_SEC = 0.1
FUNDAMENTAL_HZ = 50.0

# =============================================================================
# 1b. SUMBER SINYAL UNTUK SPEKTROGRAM BARIS 3  <-- PENTING, BACA INI
#
#     Hasil audit training-serving skew Anda sebelumnya menyimpulkan bahwa
#     versi FINAL AFCI_Pipeline.py TIDAK menerapkan LPF apapun sebelum STFT
#     (app.py sempat memakai LPF 800 Hz di jalur AI, lalu Anda hapus supaya
#     konsisten dengan AFCI_Pipeline.py). Artinya sinyal yang benar-benar
#     dilihat model Anda adalah sinyal MENTAH, bukan hasil design_and_apply_lpf().
#
#     Default di bawah ini sengaja diset "raw" agar Baris 3 (dan citra yang
#     dihasilkan) 1:1 dengan pipeline produksi Anda. Baris 2 (sinyal
#     terfilter) tetap ditampilkan hanya sebagai ilustrasi/edukasi -- ia
#     TIDAK dipakai sebagai input Baris 3 kecuali Anda ubah nilai ini.
#
#     Ganti ke "filtered" HANYA jika Anda memang sengaja ingin memvisualisasikan
#     efek hipotetis sebuah LPF terhadap spektrogram (mis. untuk bagian
#     "trade-off study" di tesis), dan sadar bahwa itu BUKAN pipeline produksi.
# =============================================================================
SPECTROGRAM_INPUT_SIGNAL = "raw"  # "raw" (rekomendasi, sesuai produksi) atau "filtered"

# =============================================================================
# 2. PLACEHOLDER PATH FILE - MODULAR
#    Isi salah satu/semua dengan path file Anda untuk melewati file picker.
#    Contoh:
#    EXCEL_NORMAL = "data/Normal_400W.xlsx"
# =============================================================================
EXCEL_NORMAL: str | None = None
EXCEL_SWITCHING: str | None = None
EXCEL_ARCING: str | None = None

CONDITIONS = ["NORMAL", "SWITCHING", "ARCING"]
CONDITION_ACCENT_COLOR = {
    "NORMAL": "#1f77b4",
    "SWITCHING": "#d68a00",
    "ARCING": "#c1272d",
}


# =============================================================================
# 3. UTILITAS INPUT INTERAKTIF (mengikuti pola interactive_evaluator_final.py)
# =============================================================================
def ask_int(prompt, default, min_val=0, max_val=None):
    while True:
        raw = input(prompt).strip()
        if raw == "":
            return default
        try:
            value = int(raw)
        except ValueError:
            print("  [!] Input harus berupa angka integer.")
            continue
        if value < min_val:
            print(f"  [!] Nilai minimal adalah {min_val}.")
            continue
        if max_val is not None and value > max_val:
            print(f"  [!] Nilai maksimal adalah {max_val}.")
            continue
        return value


def print_dataframe_preview(df, title, max_rows=15):
    preview = df.head(max_rows).copy()
    preview.columns = [f"Col_{idx}" for idx in range(preview.shape[1])]
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)
    print(f"Jumlah kolom terdeteksi: {preview.shape[1]}")
    print()
    with pd.option_context("display.max_columns", 20, "display.width", 180, "display.max_colwidth", 24):
        print(preview.to_string(index=True))
    print("=" * 78)
    print()


def series_to_float_array(series, context):
    """Konversi kolom pandas menjadi array float32, dengan pembersihan format
    angka (koma desimal, spasi ribuan) dan validasi sinyal flat/nol."""
    if series.dtype == object:
        series = (
            series.astype(str)
            .str.strip()
            .str.replace(",", ".", regex=False)
            .str.replace(" ", "", regex=False)
        )
    numeric = pd.to_numeric(series, errors="coerce")
    nan_count = int(numeric.isna().sum())
    if nan_count == len(numeric):
        raise ValueError(f"{context}: seluruh nilai kolom gagal dikonversi ke angka.")
    if nan_count > 0:
        print(f"  [PERINGATAN] {context}: {nan_count} nilai NaN diisi dengan 0.")
        numeric = numeric.fillna(0.0)

    result = numeric.to_numpy(dtype=np.float32)

    if float(np.std(result)) < 1e-6:
        raise ValueError(
            f"{context}: sinyal flat atau nol terdeteksi (std={np.std(result):.2e}). "
            f"Kemungkinan kolom yang dipilih salah."
        )
    return result


def enforce_ai_window(signal_data, target_len=AI_WINDOW_SIZE):
    """Preprocessing WAJIB yang identik dengan AFCI_Pipeline.py, diterapkan
    SEKALI di titik masuk (get_condition_signal) sehingga SETIAP turunan
    berikutnya -- Row 1 (raw), Row 2 (filtered), dan Row 3 (citra spektrogram
    yang masuk ResNet-50) -- berasal dari window 2048-sampel yang SAMA PERSIS.
    Tanpa ini, Row 3 sebelumnya juga diam-diam ikut skew: STFT dihitung dari
    seluruh kolom mentah (puluhan ribu sampel, belum di-detrend), padahal
    model sesungguhnya hanya pernah melihat window 2048-sampel yang sudah
    di-DC-detrend.

    1) Crop/pad ke AI_WINDOW_SIZE (2048) sampel tetap.
    2) DC detrending (signal -= mean(signal)) supaya gelombang AC benar-benar
       berpusat di 0 -- tanpa ini offset DC pada data mentah membuat plot
       time-domain tampak sebagai blok warna padat yang tidak informatif.
    """
    signal_data = np.asarray(signal_data, dtype=np.float32)

    if len(signal_data) > target_len:
        signal_data = signal_data[:target_len]
    elif len(signal_data) < target_len:
        signal_data = np.pad(signal_data, (0, target_len - len(signal_data)), mode="constant")

    signal_data = signal_data - np.mean(signal_data)
    return signal_data.astype(np.float32)


def sniff_csv_format(filepath, nrows=20):
    """Deteksi otomatis delimiter dan format desimal file CSV."""
    candidates = [(";", ","), (";", "."), (",", "."), (",", ",")]
    best_sep, best_decimal, best_score = ";", ",", -1.0
    for sep, decimal in candidates:
        try:
            df = pd.read_csv(filepath, sep=sep, decimal=decimal, header=None, engine="python", nrows=nrows)
        except Exception:
            continue
        if df.empty:
            continue
        numeric_score = 0.0
        if df.shape[1] > 1:
            for col_idx in range(df.shape[1]):
                col = df.iloc[:, col_idx]
                if col.dtype == object:
                    col = col.astype(str).str.replace(",", ".", regex=False)
                numeric_score += pd.to_numeric(col, errors="coerce").notna().mean()
            numeric_score /= max(df.shape[1], 1)
        score = float(df.shape[1]) + numeric_score
        if score > best_score:
            best_score, best_sep, best_decimal = score, sep, decimal
    return best_sep, best_decimal


# =============================================================================
# 4. FILE PICKER (GUI) - persis seperti interactive_evaluator_final.py
# =============================================================================
def select_file_gui(title):
    """Buka satu file picker GUI (tkinter) untuk satu kondisi sinyal."""
    if not _TKINTER_AVAILABLE:
        raise RuntimeError(
            "tkinter tidak tersedia di environment ini. "
            "Isi variabel EXCEL_NORMAL/EXCEL_SWITCHING/EXCEL_ARCING secara manual sebagai gantinya."
        )
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path_str = askopenfilename(
        parent=root,
        title=title,
        filetypes=[
            ("CSV dan Excel", "*.csv *.xlsx *.xls *.xlsm"),
            ("File CSV", "*.csv"),
            ("File Excel", "*.xlsx *.xls *.xlsm"),
            ("Semua file", "*.*"),
        ],
    )
    root.destroy()
    return Path(path_str) if path_str else None


def read_excel_interactive(filepath, label):
    xls = pd.ExcelFile(filepath)
    print()
    print(f"[EXCEL - {label}] {filepath.name}")
    print("Sheet tersedia:")
    for idx, sheet_name in enumerate(xls.sheet_names):
        print(f"  [{idx}] {sheet_name}")
    sheet_index = ask_int(
        "  Pilih indeks sheet [default=0]: ", default=0, min_val=0, max_val=len(xls.sheet_names) - 1
    )
    sheet_name = xls.sheet_names[sheet_index]

    preview = pd.read_excel(filepath, sheet_name=sheet_name, header=None, nrows=15)
    print_dataframe_preview(preview, f"PREVIEW EXCEL [{label}] - Sheet: {sheet_name}")
    max_col = max(preview.shape[1] - 1, 0)

    skiprows = ask_int("  Jumlah baris header yang di-skip [default=0]: ", default=0, min_val=0)
    default_col = 0 if preview.shape[1] == 1 else 1
    column_index = ask_int(
        f"  Indeks kolom data arus [default={default_col}]: ", default=default_col, min_val=0, max_val=max_col
    )

    df = pd.read_excel(filepath, sheet_name=sheet_name, header=None, skiprows=skiprows if skiprows > 0 else None)
    if column_index >= df.shape[1]:
        raise ValueError(f"Kolom {column_index} tidak tersedia. File hanya punya {df.shape[1]} kolom.")
    return series_to_float_array(df.iloc[:, column_index], f"{label}:{filepath.name}")


def read_csv_interactive(filepath, label):
    sep, decimal = sniff_csv_format(filepath)
    print()
    print(f"[CSV - {label}] {filepath.name}  (delimiter='{sep}', decimal='{decimal}')")
    preview = pd.read_csv(filepath, sep=sep, decimal=decimal, header=None, engine="python", nrows=15)
    print_dataframe_preview(preview, f"PREVIEW CSV [{label}] - 15 baris pertama")
    max_col = max(preview.shape[1] - 1, 0)
    default_col = 0 if preview.shape[1] == 1 else 1

    skiprows = ask_int("  Jumlah baris header yang di-skip [default=0]: ", default=0, min_val=0)
    column_index = ask_int(
        f"  Indeks kolom data arus [default={default_col}]: ", default=default_col, min_val=0, max_val=max_col
    )

    df = pd.read_csv(
        filepath, sep=sep, decimal=decimal, header=None,
        skiprows=skiprows if skiprows > 0 else None, engine="python",
    )
    if column_index >= df.shape[1]:
        raise ValueError(f"Kolom {column_index} tidak tersedia. File hanya punya {df.shape[1]} kolom.")
    return series_to_float_array(df.iloc[:, column_index], f"{label}:{filepath.name}")


def read_signal_interactive(filepath, label):
    ext = filepath.suffix.lower()
    if ext == ".csv":
        return read_csv_interactive(filepath, label)
    if ext in {".xlsx", ".xls", ".xlsm"}:
        return read_excel_interactive(filepath, label)
    raise ValueError(f"Format file tidak didukung: {ext}")


def get_condition_signal(condition_label, preset_path):
    """Ambil sinyal untuk satu kondisi: pakai preset path jika ada dan valid,
    kalau tidak buka GUI file picker."""
    print()
    print("=" * 78)
    print(f"MEMILIH FILE UNTUK KONDISI: {condition_label}")
    print("=" * 78)

    filepath = None
    if preset_path:
        candidate = Path(preset_path)
        if candidate.exists():
            filepath = candidate
            print(f"[INFO] Menggunakan path preset: {filepath}")
        else:
            print(f"[PERINGATAN] Path preset tidak ditemukan: {candidate}")
            print("             Membuka file picker sebagai gantinya...")

    if filepath is None:
        filepath = select_file_gui(f"Pilih file sinyal untuk kondisi {condition_label}")

    if filepath is None:
        print(f"[FATAL] Tidak ada file dipilih untuk kondisi {condition_label}. Program dihentikan.")
        sys.exit(1)

    signal_data = read_signal_interactive(filepath, condition_label)
    raw_len = len(signal_data)
    dc_offset_before = float(np.mean(signal_data[:min(raw_len, AI_WINDOW_SIZE)]))
    print(f"[OK] {condition_label}: {raw_len} sampel terbaca dari '{filepath.name}'")

    signal_data = enforce_ai_window(signal_data)
    action = "di-crop" if raw_len > AI_WINDOW_SIZE else ("di-pad" if raw_len < AI_WINDOW_SIZE else "pas")
    dc_offset_after = float(np.mean(signal_data))
    print(
        f"[OK] {condition_label}: AI window diterapkan -> {AI_WINDOW_SIZE} sampel "
        f"({action} dari {raw_len}). DC offset: {dc_offset_before:+.4f} A -> {dc_offset_after:+.4f} A."
    )
    return signal_data, filepath.name


# =============================================================================
# 5. DSP CORE: FILTER & MODEL-EXACT SPECTROGRAM IMAGE
# =============================================================================
def design_and_apply_lpf(signal_data, fs=FS, cutoff=LPF_CUTOFF, order=LPF_ORDER):
    """Butterworth LPF order-8, cutoff 800 Hz, zero-phase (sosfiltfilt).
    CATATAN: hasil fungsi ini HANYA dipakai untuk ilustrasi Baris 2, dan
    (opsional) sebagai input Baris 3 jika SPECTROGRAM_INPUT_SIGNAL diubah
    menjadi 'filtered'. Pipeline produksi (AFCI_Pipeline.py) tidak memanggil
    fungsi ini sebelum STFT."""
    sos = scipy_signal.butter(order, cutoff, btype="low", fs=fs, output="sos")
    filtered = scipy_signal.sosfiltfilt(sos, signal_data)
    return filtered.astype(np.float32)


def signal_to_spectrogram_image(signal: np.ndarray) -> np.ndarray:
    """Pipeline citra EXACT yang dipakai ResNet-50 Anda saat training & serving.
    Setiap tahap (STFT -> clip dB -> uint8 -> CLAHE -> JET -> RGB -> resize
    224x224 -> flip vertikal) diintegrasikan verbatim dari app.py /
    AFCI_Pipeline.py -- TIDAK diubah sedikit pun agar figure ini benar-benar
    merepresentasikan apa yang "dilihat" model, bukan interpretasi Matplotlib."""
    _, _, Sxx = scipy_signal.spectrogram(
        x        = signal,
        fs       = FS,
        window   = STFT_WINDOW,
        nperseg  = NPERSEG,
        noverlap = NOVERLAP,
        nfft     = NFFT,
    )
    Sxx_dB   = np.clip(20.0 * np.log10(Sxx + 1e-10), DB_MIN, DB_MAX)
    Sxx_norm = (Sxx_dB - DB_MIN) / (DB_MAX - DB_MIN)
    Sxx_u8   = np.clip(Sxx_norm * 255.0, 0, 255).astype(np.uint8)
    clahe     = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    Sxx_clahe = clahe.apply(Sxx_u8)
    img_bgr = cv2.applyColorMap(Sxx_clahe, cv2.COLORMAP_JET)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    return cv2.flip(img_resized, 0)


def _compute_spectrogram_axes(signal_data, fs=FS):
    """Hitung ULANG array frekuensi (f) dan waktu (t) HANYA untuk kalibrasi
    sumbu Matplotlib (extent pada ax.imshow di Baris 3). Larik magnitude
    STFT dari sini dibuang (tidak dipakai) -- citra yang benar-benar
    ditampilkan/dianalisis berasal murni dari signal_to_spectrogram_image()
    di atas, supaya tidak ada dua jalur komputasi berbeda yang bisa
    menimbulkan skew baru antara "yang digambar" vs "yang dilatih"."""
    f, t, _ = scipy_signal.spectrogram(
        x=signal_data, fs=fs, window=STFT_WINDOW,
        nperseg=NPERSEG, noverlap=NOVERLAP, nfft=NFFT,
    )
    return f, t


# =============================================================================
# 6. VISUALISASI: FIGURE 3x3 PUBLICATION-READY (IEEE STYLE)
# =============================================================================
def _symmetric_ylim(signal_windows, margin=1.15):
    """Hitung batas Y simetris (-max, +max) dari kumpulan sinyal yang sudah
    dipotong ke jendela tampil, supaya ketiga kolom bisa dibandingkan
    langsung secara visual (skala amplitudo sama)."""
    max_abs = 0.0
    for sig in signal_windows:
        if len(sig) > 0:
            max_abs = max(max_abs, float(np.max(np.abs(sig))))
    if max_abs <= 0.0:
        max_abs = 1.0
    return (-max_abs * margin, max_abs * margin)


def _style_time_domain_axis(ax):
    """Terapkan aturan estetika IEEE: hilangkan spine atas/kanan, tambahkan
    grid putus-putus abu-abu muda."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")
    ax.grid(True, linestyle="--", linewidth=0.6, color="#B0B0B0", alpha=0.6)
    ax.set_axisbelow(True)


def plot_pipeline_grid(data_dict, output_filename=OUTPUT_FILENAME, show=True):
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        plt.style.use("default")

    zoom_samples = int(round(ZOOM_WINDOW_SEC * FS))  # 300 sampel = 5 siklus 50 Hz

    # Pra-hitung batas Y simetris yang KONSISTEN lintas ketiga kolom, dihitung
    # hanya dari data di dalam jendela tampil (0 - ZOOM_WINDOW_SEC), bukan dari
    # seluruh durasi sinyal, supaya skala tetap relevan dengan yang terlihat.
    raw_windows, filt_windows = [], []
    for condition in CONDITIONS:
        d = data_dict[condition]
        raw_windows.append(d["raw"][:min(len(d["raw"]), zoom_samples)])
        filt_windows.append(d["filtered"][:min(len(d["filtered"]), zoom_samples)])
    ylim_raw = _symmetric_ylim(raw_windows)
    ylim_filt = _symmetric_ylim(filt_windows)

    fig = plt.figure(figsize=(16, 12.5), facecolor="white")

    # Kolom ke-4 (tipis) dikhususkan untuk legend kualitatif JET/CLAHE.
    gs = gridspec.GridSpec(
        3, 4, figure=fig,
        width_ratios=[1, 1, 1, 0.05],
        height_ratios=[1, 1, 1.15],
        hspace=0.85, wspace=0.30,
        left=0.07, right=0.93, top=0.88, bottom=0.06,
    )

    fig.suptitle(
        "Signal Transformation Pipeline: Empirical Data Analysis",
        fontsize=17, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.943,
        f"AI Window: {AI_WINDOW_SIZE} samples, crop/pad + DC-detrended (per AFCI_Pipeline.py)  |  "
        f"Row 2 (illustrative): Butterworth LPF Order {LPF_ORDER} @ {LPF_CUTOFF:.0f} Hz (sosfiltfilt)  |  "
        f"STFT: nperseg={NPERSEG}, noverlap={NOVERLAP}, nfft={NFFT}, window={STFT_WINDOW}  |  "
        f"Time-domain zoom: {ZOOM_WINDOW_SEC*1000:.0f} ms ({int(ZOOM_WINDOW_SEC*FUNDAMENTAL_HZ)} cycles @ 50 Hz)",
        ha="center", fontsize=8.6, color="#444444", style="italic",
    )

    spectrogram_note = (
        "RAW signal, no pre-STFT filtering (matches production AFCI_Pipeline.py)"
        if SPECTROGRAM_INPUT_SIGNAL == "raw"
        else "LPF-FILTERED signal (hypothetical/illustrative -- NOT the production path)"
    )
    fig.text(
        0.5, 0.918,
        f"Row 3 = Model-Exact Image Pipeline: STFT -> clip dB[-50,+20] -> uint8 -> "
        f"CLAHE(2.0, 8x8) -> cv2.COLORMAP_JET -> 224x224 -> vflip  |  Input: {spectrogram_note}",
        ha="center", fontsize=8.3,
        color="#8a2b00" if SPECTROGRAM_INPUT_SIGNAL == "raw" else "#444444",
        style="italic", fontweight="bold" if SPECTROGRAM_INPUT_SIGNAL == "raw" else "normal",
    )

    # Label sub-figure akademis (a)-(i), dibaca per-baris (row-major).
    subfig_labels = "abcdefghi"
    row_names = ["Raw", "Filtered", "Spectrogram (Model Input)"]

    for col_idx, condition in enumerate(CONDITIONS):
        d = data_dict[condition]
        raw, filtered = d["raw"], d["filtered"]
        spec_image = d["spec_image"]
        f_axis, t_axis = d["f"], d["t"]
        filename = d["filename"]
        accent = CONDITION_ACCENT_COLOR[condition]
        condition_title = condition.capitalize()

        t_raw = np.arange(len(raw), dtype=np.float32) / FS
        t_filt = np.arange(len(filtered), dtype=np.float32) / FS

        # ---------- ROW 1: Raw AC Current Signal (zoomed, 0-0.1 s) ----------
        ax1 = fig.add_subplot(gs[0, col_idx])
        ax1.plot(t_raw, raw, color=accent, linewidth=0.8, alpha=0.9)
        ax1.set_title(f"{condition}\n({filename})", fontsize=10.5, fontweight="bold", color=accent)
        ax1.set_xlabel("Time (s)", fontsize=8.5)
        if col_idx == 0:
            ax1.set_ylabel("Amplitude (A)", fontsize=9.5)
        ax1.tick_params(labelsize=7.5)
        ax1.set_xlim(0, ZOOM_WINDOW_SEC)
        ax1.set_ylim(*ylim_raw)
        _style_time_domain_axis(ax1)
        label_a = subfig_labels[col_idx]
        ax1.text(
            0.5, -0.42, f"({label_a}) {condition_title} - {row_names[0]}",
            transform=ax1.transAxes, ha="center", va="top", fontsize=10, fontweight="bold",
        )

        # ---------- ROW 2: Filtered Signal (800 Hz LPF, zoomed, 0-0.1 s) ----------
        ax2 = fig.add_subplot(gs[1, col_idx])
        ax2.plot(t_filt, filtered, color="#333333", linewidth=0.8, alpha=0.9)
        ax2.set_xlabel("Time (s)", fontsize=8.5)
        if col_idx == 0:
            ax2.set_ylabel("Amplitude (A)", fontsize=9.5)
        ax2.tick_params(labelsize=7.5)
        ax2.set_xlim(0, ZOOM_WINDOW_SEC)
        ax2.set_ylim(*ylim_filt)
        _style_time_domain_axis(ax2)
        label_b = subfig_labels[3 + col_idx]
        ax2.text(
            0.5, -0.42, f"({label_b}) {condition_title} - {row_names[1]}",
            transform=ax2.transAxes, ha="center", va="top", fontsize=10, fontweight="bold",
        )

        # ---------- ROW 3: Model-Exact Spectrogram Image (OpenCV pipeline) ----------
        ax3 = fig.add_subplot(gs[2, col_idx])
        # extent: sumbu waktu & frekuensi asli, meskipun citra sudah di-resize
        # ke 224x224 -- ini murni untuk kalibrasi sumbu, TIDAK memengaruhi
        # nilai piksel yang sudah dihasilkan signal_to_spectrogram_image().
        extent = [float(t_axis[0]), float(t_axis[-1]), float(f_axis[0]), float(f_axis[-1])]
        ax3.imshow(spec_image, extent=extent, aspect="auto", origin="upper", interpolation="nearest")
        if SPECTROGRAM_INPUT_SIGNAL == "filtered":
            ax3.axhline(
                LPF_CUTOFF, color="white", linestyle="--", linewidth=1.5, alpha=0.9,
                label=f"{LPF_CUTOFF:.0f} Hz Cutoff (Brick-Wall)",
            )
            ax3.legend(loc="upper right", fontsize=6.8, framealpha=0.75, labelcolor="black")
        ax3.set_ylim(0, 1500)
        ax3.set_xlim(extent[0], extent[1])
        ax3.set_xlabel("Time (s)", fontsize=8.5)
        if col_idx == 0:
            ax3.set_ylabel("Frequency (Hz)", fontsize=9.5)
        ax3.tick_params(labelsize=7.5)
        ax3.grid(False)
        label_c = subfig_labels[6 + col_idx]
        ax3.text(
            0.5, -0.30, f"({label_c}) {condition_title} - {row_names[2]}",
            transform=ax3.transAxes, ha="center", va="top", fontsize=10, fontweight="bold",
        )

    # ---------- Legend kualitatif JET (kanan, hanya untuk baris spektrogram) ----------
    # BUKAN colorbar dB linear: setelah CLAHE, pemetaan warna->dB bersifat
    # lokal/adaptif per tile (8x8), sehingga colorbar dB yang presisi akan
    # menyesatkan. Legend ini hanya menunjukkan arah "Low -> High" JET.
    cbar_ax = fig.add_subplot(gs[2, 3])
    gradient = np.linspace(1.0, 0.0, 256).reshape(-1, 1)
    cbar_ax.imshow(gradient, aspect="auto", cmap=CMAP, extent=[0, 1, 0, 1], origin="upper")
    cbar_ax.set_xticks([])
    cbar_ax.set_yticks([0, 1])
    cbar_ax.set_yticklabels(["Low", "High"], fontsize=8)
    cbar_ax.yaxis.tick_right()
    for spine in cbar_ax.spines.values():
        spine.set_visible(False)
    cbar_ax.set_title("Relative\nPower\n(JET,\nCLAHE)", fontsize=7.2, pad=6)

    fig.savefig(output_filename, dpi=FIGURE_DPI, bbox_inches="tight")
    print()
    print(f"[OK] Figure disimpan: {Path(output_filename).resolve()}")
    print(f"     Resolusi: {FIGURE_DPI} DPI")

    if show:
        plt.show()
    else:
        plt.close(fig)


# =============================================================================
# 7. MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="empirical_pipeline_visualizer.py - Figure 3x3 pipeline AFCI (Raw -> LPF -> Model-Exact Spectrogram Image)."
    )
    parser.add_argument("--output", default=OUTPUT_FILENAME, help=f"Nama file output PNG. Default: {OUTPUT_FILENAME}")
    parser.add_argument("--no-show", action="store_true", help="Jangan tampilkan window figure, hanya simpan file.")
    args = parser.parse_args()

    print()
    print("=" * 78)
    print("empirical_pipeline_visualizer.py - AFCI Empirical Pipeline Figure Generator")
    print(f"FS={FS} Hz | AI Window={AI_WINDOW_SIZE} sampel (crop/pad + DC-detrend, per AFCI_Pipeline.py)")
    print(f"LPF (Row 2, ilustratif): Butterworth Order {LPF_ORDER} @ {LPF_CUTOFF:.0f} Hz")
    print(f"STFT: nperseg={NPERSEG}, noverlap={NOVERLAP}, nfft={NFFT}, window={STFT_WINDOW}")
    print(f"Row 3 image pipeline: dB[{DB_MIN},{DB_MAX}] -> uint8 -> CLAHE -> JET -> 224x224 -> vflip")
    print(f"Row 3 input signal  : {SPECTROGRAM_INPUT_SIGNAL.upper()}")
    print("=" * 78)

    preset_paths = {
        "NORMAL": EXCEL_NORMAL,
        "SWITCHING": EXCEL_SWITCHING,
        "ARCING": EXCEL_ARCING,
    }

    data_dict = {}
    for condition in CONDITIONS:
        try:
            raw_signal, filename = get_condition_signal(condition, preset_paths[condition])
        except Exception as e:
            print(f"[FATAL] Gagal membaca sinyal untuk kondisi {condition}: {e}")
            sys.exit(1)

        filtered_signal = design_and_apply_lpf(raw_signal)  # Row 2, ilustratif

        spectrogram_source = raw_signal if SPECTROGRAM_INPUT_SIGNAL == "raw" else filtered_signal
        spec_image = signal_to_spectrogram_image(spectrogram_source)
        f_axis, t_axis = _compute_spectrogram_axes(spectrogram_source)

        data_dict[condition] = {
            "filename": filename,
            "raw": raw_signal,
            "filtered": filtered_signal,
            "spec_image": spec_image,
            "f": f_axis,
            "t": t_axis,
        }

    print()
    print("[INFO] Semua kondisi sudah dibaca dan diproses. Membuat figure 3x3...")
    plot_pipeline_grid(data_dict, output_filename=args.output, show=not args.no_show)
    print()
    print("[SELESAI] Program selesai.")


if __name__ == "__main__":
    main()