# Dataset & Preprocessing

Raw DAQ captures (`.tdms`, `.xlsx`, `.csv`) and generated spectrogram images are excluded from Git due to file size. This document summarizes the dataset design and preprocessing pipeline implemented in [`src/data_pipeline.py`](../src/data_pipeline.py).

## Primary NI DAQ Dataset

Recorded in the High-Voltage Laboratory, Department of Electrical Engineering, Institut Teknologi Sepuluh Nopember (ITS), using a **National Instruments (NI) DAQ** with a controlled arcing chamber (servo-adjusted electrode gap) across three operational classes:

| Condition | Load Variations (Resistive) | THD Variations | Windows per Combination | Subtotal |
| --- | --- | --- | --- | --- |
| **Normal** (steady-state) | 400 W, 700 W, 1000 W, 1300 W | 10–20%, 20–30%, 30–40% | 10 | 120 |
| **Switching** (mechanical contact bounce) | 400 W (and mixed transient tests) | 10–20%, 20–30%, 30–40% | 10 | 30* |
| **Arcing** (series & parallel plasma chamber) | 400 W, 700 W, 1000 W, 1300 W | 10–20%, 20–30%, 30–40% | 10 | 120 |

> *Note: In the thesis text (Chapter 4, Table 4.1–4.2), the combined balanced distribution totals **360 primary windows** across Normal, Switching, and Arcing.*

## Leakage-Free V6.2 Pipeline (`src/data_pipeline.py`)

1. **Raw Split Before Augmentation**: Signals are split into training and **True Held-Out Test** sets *before* any augmentation to prevent data leakage.
2. **Windowing & DC Detrending**: Fixed `2048`-sample windows at `fs = 3000 Hz` (crop/zero-pad + subtract mean).
3. **Physics-Consistent Augmentation (Train Only)**: Linear time-shift with zero-padding (replacing circular `np.roll` to avoid artificial step edges in short switching transients).
4. **Multidomain STFT Transformation**:
   - `scipy.signal.spectrogram` (`window="hamming"`, `nperseg=256`, `noverlap=192`, `nfft=1024`)
   - Absolute dB clipping `[-50 dB, +20 dB]` → `uint8 [0, 255]`
   - CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`)
   - `cv2.COLORMAP_JET` (`BGR → RGB`) → Resize `224×224` → Vertical flip (low frequencies at bottom).

## Running the Pipeline

Set paths via environment variables (or place data under `data/raw/`):

```bash
export AFCI_IEEE_DIR="data/raw/ieee"
export AFCI_CUSTOM_DIR="data/raw/custom"
export AFCI_TRAIN_DIR="data/processed/train"
export AFCI_TEST_DIR="data/processed/test"

python src/data_pipeline.py
```
