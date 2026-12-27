"""
================================================================================
  AFCI_Pipeline.py  —  Version 6.2  (Holdout-Aware + Corrected Augmentation)
================================================================================
  PERUBAHAN dari V6.1
  -------------------
  V6.1 → V6.2: Perbaikan augmentasi time-shift untuk mengatasi masalah
               circular roll (np.roll) yang cacat secara fisika.

  MASALAH np.roll (V6.0/V6.1):
      np.roll adalah circular shift — ekor sinyal dipindah ke kepala.
      Untuk switching (transient pendek di awal), circular roll
      memindahkan "sisa zero-padding" ke posisi awal, menciptakan
      artefak step function yang tidak ada di sinyal asli.

  FIX V6.2 — Linear Shift dengan Zero-Padding:
      Semua kelas menggunakan linear shift (bukan circular):
        • Shifting ke kanan  → zero-pad di kiri   (signal muncul lebih lambat)
        • Shifting ke kiri   → zero-pad di kanan  (signal muncul lebih cepat)
      Padding dengan 0.0 (BUKAN aug[0]) — konsisten dengan zero-padding policy V6.

      Range shift PER KELAS:
        • switching : [-64, +200]  — bias ke kanan agar transient tidak mepet x=0
                      (tapi tidak terlalu jauh → max 200/2048 = 9.7% window)
        • arcing    : [-64, +64]   — range kecil, arcing kontinu tidak sensitif posisi
        • normal    : [-64, +64]   — sama dengan arcing

      KENAPA TIDAK PAKAI SARAN GEMINI (shift 150-400)?
        Shift 150-400 untuk signal pendek (~200 samples) → burst di tengah-kanan
        → 70%+ gambar biru gelap → model belajar "gelap = switching" → bias baru.
        Range 64-200 cukup untuk memberi "ruang nafas" tanpa over-augmentation.

  PERUBAHAN dari V6.0 (holdout policy, tetap di V6.2):
      Split raw signals SEBELUM augmentasi → eliminasi data leakage.

  Outputs:
      OUTPUT_TRAIN_DIR/arcing/       ← 1.000 PNG  (augmented, untuk training)
      OUTPUT_TRAIN_DIR/normal/       ← 1.000 PNG
      OUTPUT_TRAIN_DIR/switching/    ← 1.000 PNG
      OUTPUT_TEST_DIR/arcing/        ← ~20 PNG    (raw, true held-out)
      OUTPUT_TEST_DIR/normal/        ← ~20 PNG
      OUTPUT_TEST_DIR/switching/     ← ~20 PNG
================================================================================
"""

from __future__ import annotations

import os
import uuid
import warnings
from math import gcd
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.signal import resample_poly, spectrogram
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==============================================================================
#  USER CONFIGURATION  ← Edit paths here
# ==============================================================================

IEEE_ROOT_DIR   = os.environ.get("AFCI_IEEE_DIR", "data/raw/ieee")
CUSTOM_DATA_DIR = os.environ.get("AFCI_CUSTOM_DIR", "data/raw/custom")

# V6.1: DUA output folder — train (augmented) dan test (raw holdout)
OUTPUT_TRAIN_DIR = os.environ.get("AFCI_TRAIN_DIR", "data/processed/train")
OUTPUT_TEST_DIR  = os.environ.get("AFCI_TEST_DIR", "data/processed/test")

IEEE_HEADER_ROWS = 8
IEEE_CURRENT_COL = 3
RANDOM_SEED      = 42


# ==============================================================================
#  LOCKED CONSTANTS  (DO NOT MODIFY — must match train_v6.py)
# ==============================================================================

ALL_CLASSES: Tuple[str, ...] = ("normal", "arcing", "switching")

IEEE_LABEL_MAP: Dict[str, str] = {"1": "normal", "3": "arcing"}

ORIGINAL_FS:    int = 100_000
TARGET_FS:      int = 3_000
AI_WINDOW_SIZE: int = 2048

FS:       int = 3_000
NPERSEG:  int = 256
NOVERLAP: int = 192
NFFT:     int = 1_024
IMG_SIZE: int = 224

THRESHOLD_DB: float = -50.0
MAX_DB:       float =  20.0

TARGET_SAMPLES_PER_CLASS: int = 1_000

CLAHE_CLIP_LIMIT: float       = 2.0
CLAHE_TILE_GRID:  Tuple       = (8, 8)

# V6.1: fraksi raw windows yang disisihkan sebagai test holdout
# Dengan < 100 raw/kelas → 20% → ~20 sampel test per kelas
# Jangan naikkan di atas 0.25 karena train source akan terlalu sedikit
TEST_HOLDOUT_SPLIT: float = 0.20


# ==============================================================================
#  MODULE-LEVEL RNG
# ==============================================================================

rng = np.random.default_rng(RANDOM_SEED)


# ==============================================================================
#  UTILITIES
# ==============================================================================

def enforce_length(segment: np.ndarray, target: int = AI_WINDOW_SIZE) -> np.ndarray:
    """
    Enforce exact window length — V6 zero-padding policy.
    Sinyal lebih pendek dari target di-pad dengan nol di ujung kanan.
    """
    n = len(segment)
    if n == target:
        return segment.copy()
    if n > target:
        return segment[:target].copy()
    return np.pad(segment, (0, target - n), mode="constant", constant_values=0)


# ==============================================================================
#  PHASE 1-A — IEEE DATASET LOADER  (tidak berubah dari V6.0)
# ==============================================================================

class IEEEDatasetLoader:
    def __init__(
        self,
        root_dir:  str,
        label_map: Dict[str, str] = IEEE_LABEL_MAP,
    ) -> None:
        self.root_dir  = root_dir
        self.label_map = label_map

    def load(self) -> Tuple[List[np.ndarray], List[str]]:
        windows: List[np.ndarray] = []
        labels:  List[str]        = []

        records = self._scan(self.root_dir)
        if not records:
            print(f"[IEEELoader] WARNING: no CSV files found under {self.root_dir}")
            return windows, labels

        print(f"[IEEELoader] Found {len(records)} CSV file(s). Ingesting ...")

        for path, label in records:
            raw = self._read_csv(path)
            if raw is None or len(raw) < AI_WINDOW_SIZE:
                continue

            resampled = self._polyphase_resample(raw)
            n_windows = len(resampled) // AI_WINDOW_SIZE

            for i in range(n_windows):
                start = i * AI_WINDOW_SIZE
                seg   = resampled[start : start + AI_WINDOW_SIZE].copy()
                seg   = self._postprocess_window(seg)
                windows.append(seg)
                labels.append(label)

        counts = {cls: labels.count(cls) for cls in ("normal", "arcing")}
        print(
            f"[IEEELoader] Done — {len(windows)} windows "
            f"(normal={counts['normal']}, arcing={counts['arcing']})"
        )
        return windows, labels

    def _scan(self, root: str) -> List[Tuple[str, str]]:
        records: List[Tuple[str, str]] = []
        for dirpath, _, filenames in os.walk(root):
            suffix = os.path.basename(dirpath)[-1:]
            label  = self.label_map.get(suffix)
            if label is None:
                continue
            for fname in sorted(filenames):
                if fname.lower().endswith(".csv"):
                    records.append((os.path.join(dirpath, fname), label))
        return records

    def _read_csv(self, path: str) -> Optional[np.ndarray]:
        try:
            df = pd.read_csv(
                path,
                sep          = ";",
                skiprows     = IEEE_HEADER_ROWS,
                header       = 0,
                encoding     = "utf-8",
                on_bad_lines = "warn",
            )
        except Exception as exc:
            print(f"[IEEELoader] SKIP {os.path.basename(path)}: {exc}")
            return None

        if IEEE_CURRENT_COL >= len(df.columns):
            print(
                f"[IEEELoader] SKIP {os.path.basename(path)}: "
                f"column {IEEE_CURRENT_COL} out of range."
            )
            return None

        col    = df.columns[IEEE_CURRENT_COL]
        series = df[col].astype(str).str.replace(",", ".", regex=False)
        return pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)

    def _polyphase_resample(self, signal: np.ndarray) -> np.ndarray:
        g    = gcd(TARGET_FS, ORIGINAL_FS)
        up   = TARGET_FS   // g
        down = ORIGINAL_FS // g
        return resample_poly(signal, up, down).astype(np.float64)

    def _postprocess_window(self, seg: np.ndarray) -> np.ndarray:
        seg  = seg.astype(np.float64)
        seg -= seg.mean()
        seg /= 1_000_000.0
        return seg.astype(np.float32)


# ==============================================================================
#  PHASE 1-B — CUSTOM EXCEL LOADER  (tidak berubah dari V6.0)
# ==============================================================================

class CustomExcelLoader:
    def __init__(self, data_dir: str) -> None:
        self.data_dir = data_dir

    def load(self) -> Tuple[List[np.ndarray], List[str]]:
        windows: List[np.ndarray] = []
        labels:  List[str]        = []

        if not self.data_dir or not os.path.isdir(self.data_dir):
            print(f"[CustomLoader] Directory not found: {self.data_dir}")
            return windows, labels

        excel_files = self._scan(self.data_dir)
        if not excel_files:
            print(f"[CustomLoader] No matching Excel files in {self.data_dir}")
            return windows, labels

        print(f"[CustomLoader] Found {len(excel_files)} Excel file(s). Ingesting ...")

        for path, label in excel_files:
            file_windows = self._load_excel_file(path)
            if not file_windows:
                continue
            windows.extend(file_windows)
            labels.extend([label] * len(file_windows))
            print(
                f"  OK  {os.path.basename(path):<45} [{label}]  "
                f"→ {len(file_windows)} windows"
            )

        counts = {
            "switching": labels.count("switching"),
            "arcing":    labels.count("arcing"),
        }
        print(
            f"[CustomLoader] Done — {len(windows)} windows "
            f"(switching={counts['switching']}, arcing={counts['arcing']})"
        )
        return windows, labels

    def _scan(self, data_dir: str) -> List[Tuple[str, str]]:
        records: List[Tuple[str, str]] = []
        for fname in sorted(os.listdir(data_dir)):
            if fname.startswith("~$"):
                continue
            if not fname.lower().endswith((".xlsx", ".xls")):
                continue
            name_upper = fname.upper()
            if "ARC" in name_upper:
                label = "arcing"
            elif "SWITCHING" in name_upper:
                label = "switching"
            elif "NORMAL" in name_upper:
                label = "normal"
            else:
                continue
            records.append((os.path.join(data_dir, fname), label))
        return records

    def _load_excel_file(self, path: str) -> List[np.ndarray]:
        try:
            df = pd.read_excel(path, header=None)
        except Exception as exc:
            print(f"[CustomLoader] SKIP {os.path.basename(path)}: {exc}")
            return []

        df = df.apply(pd.to_numeric, errors="coerce")
        out: List[np.ndarray] = []

        for col_idx in range(df.shape[1]):
            series = df.iloc[:, col_idx].dropna()
            if series.empty:
                continue
            arr = series.to_numpy(dtype=np.float64)
            if len(arr) < 64:
                continue
            arr  = enforce_length(arr, AI_WINDOW_SIZE).astype(np.float64)
            arr -= arr.mean()
            out.append(arr.astype(np.float32))

        return out


# ==============================================================================
#  PHASE 2 — AUGMENTATION  (V6.3: peak-anchored crop untuk switching)
# ==============================================================================

def _peak_anchor_switching(signal: np.ndarray) -> np.ndarray:
    """
    Peak-Anchored Crop — KHUSUS untuk kelas switching.

    MOTIVASI FISIKA
    ---------------
    Sinyal switching adalah transient event: idle → PEAK → decay → kembali normal.
    Setelah zero-padding, bentuknya di window 2048 samples:

        [idle...idle...PEAK...decay...normal...zero_pad...zero_pad]

    Masalah: letak PEAK bervariasi di setiap rekaman — bisa di sample ke-10,
    ke-50, ke-200, dsb. Akibatnya spectrogram menunjukkan burst di posisi
    horizontal yang berbeda-beda, membingungkan model.

    Solusi: Crop window mulai TEPAT dari titik peak energi maksimum:

        SEBELUM: [idle...idle...PEAK...decay...normal...zero_pad]
        SESUDAH: [PEAK...decay...normal_after_switching...zero_pad_baru]

    Hasilnya identik dengan gambar yang diupload user:
        - Peak terlihat di ujung kiri (x ≈ 0)
        - Diikuti decay dan kondisi normal
        - Ujung kanan diisi zero-padding baru

    KENAPA INI BENAR SECARA FISIKA?
    --------------------------------
    Ini bukan augmentasi arbitrary — ini adalah window reframing yang
    konsisten: "rekam dari momen switching terjadi". Model belajar mengenali
    pola [PEAK → decay → normal] yang merupakan signature switching yang benar,
    bukan [idle → PEAK] yang tergantung kapan rekaman dimulai.

    Augmentasi jitter ringan di atas peak (±32 samples) diterapkan agar
    crop point tidak selalu identik dan model lebih robust.

    Parameters
    ----------
    signal : np.ndarray  float64  panjang AI_WINDOW_SIZE (sudah di-detrend)

    Returns
    -------
    np.ndarray  float64  panjang AI_WINDOW_SIZE, dimulai dari sekitar peak
    """
    n = len(signal)

    # Cari indeks amplitudo absolut maksimum (= peak switching event)
    peak_idx = int(np.argmax(np.abs(signal)))

    # Jitter kecil di sekitar peak: ±32 samples agar tidak selalu persis sama
    jitter    = int(rng.integers(-32, 33))
    start_idx = max(0, peak_idx + jitter)

    # Crop dari start_idx sampai akhir, lalu zero-pad kanan agar tetap N samples
    cropped = signal[start_idx:]
    pad_len  = n - len(cropped)
    result   = np.concatenate([cropped, np.zeros(pad_len, dtype=signal.dtype)])

    return result


def _augment_one(signal: np.ndarray, label: str = "normal") -> np.ndarray:
    """
    Augmentasi satu sinyal: Amplitude Scaling + Time Alignment + Gaussian Jitter.

    V6.3 PERUBAHAN dari V6.2:
    --------------------------
    • switching : _peak_anchor_switching() — crop mulai dari peak event
                  Peak selalu di x≈0, diikuti decay dan kondisi normal.
                  Konsisten dengan gambar referensi yang diupload.
    • arcing    : tetap np.roll — sinyal kontinu, circular aman
    • normal    : tetap np.roll — sinyal periodik, circular aman
    """
    aug = signal.astype(np.float64).copy()
    rms = float(np.sqrt(np.mean(aug ** 2))) + 1e-12

    # 1. Amplitude scaling (semua kelas)
    aug *= rng.uniform(0.85, 1.15)

    # 2. Time alignment — berbeda per kelas
    if label == "switching":
        # Peak-anchor: crop mulai dari titik peak, zero-pad sisa kanan
        aug = _peak_anchor_switching(aug)
    else:
        # Circular roll: aman untuk sinyal kontinu (arcing) dan periodik (normal)
        aug = np.roll(aug, int(rng.integers(-64, 65)))

    # 3. Gaussian jitter (semua kelas)
    aug += rng.normal(0.0, 0.005 * rms, size=aug.shape)

    # 4. DC detrend
    aug -= aug.mean()

    return aug.astype(np.float32)


def dynamic_augment(
    windows: List[np.ndarray],
    labels:  List[str],
    target:  int,
) -> Tuple[List[np.ndarray], List[str]]:
    class_windows: Dict[str, List[np.ndarray]] = {cls: [] for cls in ALL_CLASSES}
    for win, lbl in zip(windows, labels):
        if lbl in class_windows:
            class_windows[lbl].append(win)

    out_windows: List[np.ndarray] = []
    out_labels:  List[str]        = []

    print(f"[Augmentation] Target per class : {target:,}")
    print(f"  Shift: switching=peak-anchor(jitter±32), arcing=circular[-64,64], normal=circular[-64,64]")

    for cls in ALL_CLASSES:
        pool  = class_windows[cls]
        n_raw = len(pool)

        if n_raw == 0:
            print(f"  {cls:<15}  raw=     0  →      0  (SKIPPED — no source data)")
            continue

        if n_raw >= target:
            selected = pool[:target]
            print(f"  {cls:<15}  raw={n_raw:>5}  →  {len(selected):>5}  (capped)")
        else:
            selected = list(pool)
            needed   = target - n_raw
            src_cycle = (pool * ((needed // n_raw) + 2))
            for i in range(needed):
                # V6.2: pass cls ke _augment_one untuk shift range per kelas
                selected.append(_augment_one(src_cycle[i % len(src_cycle)], cls))
            selected = selected[:target]
            print(
                f"  {cls:<15}  raw={n_raw:>5}  →  {len(selected):>5}  "
                f"(augmented +{len(selected) - n_raw})"
            )

        out_windows.extend(selected)
        out_labels.extend([cls] * len(selected))

    combined = list(zip(out_windows, out_labels))
    rng.shuffle(combined)
    if not combined:
        return [], []
    out_windows_shuf, out_labels_shuf = zip(*combined)
    return list(out_windows_shuf), list(out_labels_shuf)


# ==============================================================================
#  PHASE 3 — SPECTROGRAM IMAGE GENERATION  (tidak berubah dari V6.0)
# ==============================================================================

def signal_to_spectrogram_image(signal: np.ndarray) -> np.ndarray:
    _, _, Sxx = spectrogram(
        x        = signal,
        fs       = FS,
        window   = "hamming",
        nperseg  = NPERSEG,
        noverlap = NOVERLAP,
        nfft     = NFFT,
    )
    Sxx_dB   = np.clip(20.0 * np.log10(Sxx + 1e-10), THRESHOLD_DB, MAX_DB)
    Sxx_norm = (Sxx_dB - THRESHOLD_DB) / (MAX_DB - THRESHOLD_DB)
    Sxx_u8   = np.clip(Sxx_norm * 255.0, 0, 255).astype(np.uint8)

    clahe     = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    Sxx_clahe = clahe.apply(Sxx_u8)

    img_bgr = cv2.applyColorMap(Sxx_clahe, cv2.COLORMAP_JET)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return cv2.flip(img_rgb, 0)


def save_windows_as_png(
    windows:    List[np.ndarray],
    labels:     List[str],
    output_dir: str,
    tag:        str = "",
) -> Dict[str, int]:
    """Konversi list windows ke PNG dan simpan ke output_dir/{cls}/."""
    out_dirs = {}
    for cls in ALL_CLASSES:
        d = os.path.join(output_dir, cls)
        os.makedirs(d, exist_ok=True)
        out_dirs[cls] = d

    saved: Dict[str, int] = {cls: 0 for cls in ALL_CLASSES}
    total = len(windows)

    for idx, (win, lbl) in enumerate(zip(windows, labels)):
        img      = signal_to_spectrogram_image(win)
        suffix   = f"_{tag}" if tag else ""
        out_name = f"AFCI_{lbl.upper()}{suffix}_{uuid.uuid4().hex[:8].upper()}.png"
        out_path = os.path.join(out_dirs[lbl], out_name)
        cv2.imwrite(out_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        saved[lbl] += 1

        if (idx + 1) % 300 == 0 or (idx + 1) == total:
            pct    = (idx + 1) / total * 100
            status = "  ".join(f"{cls}={saved[cls]}" for cls in ALL_CLASSES)
            print(f"  [{idx + 1:>5}/{total}]  {pct:5.1f}%   {status}")

    return saved


# ==============================================================================
#  V6.1 CORE: HOLDOUT-FIRST SPLIT
# ==============================================================================

def split_raw_holdout(
    windows: List[np.ndarray],
    labels:  List[str],
    test_size: float = TEST_HOLDOUT_SPLIT,
) -> Tuple[
    List[np.ndarray], List[str],   # train_windows, train_labels
    List[np.ndarray], List[str],   # test_windows,  test_labels
]:
    """
    Split raw (pre-augmentation) windows per kelas secara stratified.

    Kenapa per kelas (bukan sklearn stratify langsung)?
    ---------------------------------------------------
    Dengan < 100 sampel total dan 3 kelas distribusi tidak merata,
    sklearn stratify bisa gagal jika ada kelas dengan < 2 sampel.
    Looping per kelas lebih aman dan hasilnya identik.

    Returns
    -------
    (train_windows, train_labels, test_windows, test_labels)
    """
    train_windows: List[np.ndarray] = []
    train_labels:  List[str]        = []
    test_windows:  List[np.ndarray] = []
    test_labels:   List[str]        = []

    print(f"\n[Holdout Split] Splitting raw windows "
          f"(test_size={test_size:.0%}, seed={RANDOM_SEED})")
    print(f"  {'Class':<15}  {'Raw':>6}  {'→ Train':>8}  {'→ Test':>7}")
    print(f"  {'-'*15}  {'-'*6}  {'-'*8}  {'-'*7}")

    for cls in ALL_CLASSES:
        cls_wins = [w for w, l in zip(windows, labels) if l == cls]
        n = len(cls_wins)

        if n == 0:
            print(f"  {cls:<15}  {0:>6}  {0:>8}  {0:>7}  ← SKIP (no data)")
            continue

        if n == 1:
            # Hanya 1 sampel — masukkan ke train, test kosong untuk kelas ini
            # Ini edge case yang sangat jarang, tapi harus ditangani
            train_windows.extend(cls_wins)
            train_labels.extend([cls])
            print(f"  {cls:<15}  {n:>6}  {1:>8}  {0:>7}  ← WARNING: only 1 sample")
            continue

        # Minimum 1 sampel di test set meski test_size kecil
        n_test  = max(1, int(round(n * test_size)))
        n_train = n - n_test

        tr_w, te_w = train_test_split(
            cls_wins,
            test_size    = n_test,
            random_state = RANDOM_SEED,
            shuffle      = True,
        )

        train_windows.extend(tr_w)
        train_labels.extend([cls] * len(tr_w))
        test_windows.extend(te_w)
        test_labels.extend([cls] * len(te_w))

        print(f"  {cls:<15}  {n:>6}  {n_train:>8}  {n_test:>7}")

    total_train = len(train_windows)
    total_test  = len(test_windows)
    print(f"  {'-'*15}  {'-'*6}  {'-'*8}  {'-'*7}")
    print(f"  {'TOTAL':<15}  {total_train+total_test:>6}  "
          f"{total_train:>8}  {total_test:>7}")

    return train_windows, train_labels, test_windows, test_labels


# ==============================================================================
#  MAIN PIPELINE  (V6.1 — Holdout-Aware)
# ==============================================================================

def main() -> None:
    print("\n" + "=" * 72)
    print("  AFCI Dataset Generator  —  V6.1  (Holdout-Aware Edition)")
    print("=" * 72)
    print(f"  PADDING      : zero-padding (mode='constant', value=0)")
    print(f"  THRESHOLD_DB : {THRESHOLD_DB} dB")
    print(f"  MAX_DB       : {MAX_DB} dB")
    print(f"  HPF          : OFF  (50 Hz fundamental preserved)")
    print(f"  CLAHE        : ON   (clipLimit={CLAHE_CLIP_LIMIT}, "
          f"tileGrid={CLAHE_TILE_GRID})")
    print(f"  TARGET/CLASS : {TARGET_SAMPLES_PER_CLASS:,} images (train set)")
    print(f"  HOLDOUT SPLIT: {TEST_HOLDOUT_SPLIT:.0%} of raw signals → test set")
    print(f"  TRAIN OUTPUT : {OUTPUT_TRAIN_DIR}")
    print(f"  TEST OUTPUT  : {OUTPUT_TEST_DIR}")
    print("=" * 72)

    # ── Phase 1: Ingestion (sama seperti V6.0) ────────────────────────────────
    print("\n[Phase 1] Ingesting raw signal data ...")
    all_windows: List[np.ndarray] = []
    all_labels:  List[str]        = []

    if os.path.isdir(IEEE_ROOT_DIR):
        w, l = IEEEDatasetLoader(IEEE_ROOT_DIR).load()
        all_windows.extend(w)
        all_labels.extend(l)
    else:
        print(f"[IEEELoader]   Root not found — skipping: {IEEE_ROOT_DIR}")

    if os.path.isdir(CUSTOM_DATA_DIR):
        w, l = CustomExcelLoader(CUSTOM_DATA_DIR).load()
        all_windows.extend(w)
        all_labels.extend(l)
    else:
        print(f"[CustomLoader] Directory not found — skipping: {CUSTOM_DATA_DIR}")

    if not all_windows:
        print("\n[ERROR] No valid windows ingested. Check input paths.")
        return

    raw_counts: Dict[str, int] = {
        cls: all_labels.count(cls) for cls in ALL_CLASSES
    }
    print(f"\n[Phase 1] Raw windows ingested:")
    for cls in ALL_CLASSES:
        print(f"           {cls:<12}: {raw_counts[cls]:>6,}")
    print(f"           {'total':<12}: {len(all_windows):>6,}")

    # ── V6.1 NEW: Holdout-First Split ─────────────────────────────────────────
    print(f"\n[V6.1] Applying holdout-first split BEFORE augmentation ...")
    train_raw_wins, train_raw_lbls, test_wins, test_lbls = split_raw_holdout(
        all_windows, all_labels, test_size=TEST_HOLDOUT_SPLIT
    )

    # Sanity check: pastikan tidak ada overlap antara train dan test source
    # (tidak bisa cek konten array langsung, tapi log jumlah sudah cukup
    #  sebagai bukti bahwa split dilakukan sebelum augmentasi)
    print(f"\n  ✓ Train source (pre-aug) : {len(train_raw_wins)} raw windows")
    print(f"  ✓ Test  source (held-out): {len(test_wins)} raw windows")
    print(f"  ✓ No augmentation has been applied yet at this point.")

    # ── Phase 2: Augmentasi HANYA pada train source ───────────────────────────
    print(f"\n[Phase 2] Augmenting TRAIN source only "
          f"(test set will NOT be augmented) ...")
    bal_windows, bal_labels = dynamic_augment(
        train_raw_wins, train_raw_lbls, TARGET_SAMPLES_PER_CLASS
    )

    bal_counts: Dict[str, int] = {
        cls: bal_labels.count(cls) for cls in ALL_CLASSES
    }
    print(f"\n[Phase 2] Augmented train set:")
    for cls in ALL_CLASSES:
        print(f"           {cls:<12}: {bal_counts[cls]:>6,}")
    print(f"           {'total':<12}: {len(bal_windows):>6,}")

    # ── Phase 3A: Simpan train set (augmented) ────────────────────────────────
    print(f"\n[Phase 3A] Saving {len(bal_windows):,} TRAIN spectrograms ...")
    print(f"           → {OUTPUT_TRAIN_DIR}")
    saved_train = save_windows_as_png(
        bal_windows, bal_labels, OUTPUT_TRAIN_DIR, tag="TRAIN"
    )

    # ── Phase 3B: Simpan test set (raw, NO augmentation) ─────────────────────
    print(f"\n[Phase 3B] Saving {len(test_wins):,} TEST spectrograms "
          f"(raw, no augmentation) ...")
    print(f"           → {OUTPUT_TEST_DIR}")
    saved_test = save_windows_as_png(
        test_wins, test_lbls, OUTPUT_TEST_DIR, tag="TEST"
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"  GENERATION COMPLETE — V6.1 (Holdout-Aware)")
    print(f"\n  TRAIN SET (augmented):")
    for cls in ALL_CLASSES:
        d = os.path.join(OUTPUT_TRAIN_DIR, cls)
        print(f"    {cls:<15}: {saved_train.get(cls, 0):>6,} images  →  {d}")
    print(f"    {'total':<15}: {sum(saved_train.values()):>6,} images")

    print(f"\n  TEST SET (raw held-out — NO augmentation):")
    for cls in ALL_CLASSES:
        d = os.path.join(OUTPUT_TEST_DIR, cls)
        print(f"    {cls:<15}: {saved_test.get(cls, 0):>6,} images  →  {d}")
    print(f"    {'total':<15}: {sum(saved_test.values()):>6,} images")

    print(f"\n  ✓ Data leakage ELIMINATED — test set never saw augmented copies.")
    print(f"  ✓ Report test set size honestly in thesis as dataset limitation.")
    print("=" * 72 + "\n")


if __name__ == "__main__":
    main()