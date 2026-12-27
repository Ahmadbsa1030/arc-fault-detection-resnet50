# Real-Time Low-Voltage Arc Fault Detection (ResNet-50 + STFT + TensorRT)

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-ResNet--50-FF6F00?logo=tensorflow&logoColor=white)
![TensorRT](https://img.shields.io/badge/NVIDIA-TensorRT%20FP16-76B900?logo=nvidia&logoColor=white)
![Jetson Nano](https://img.shields.io/badge/Edge%20AI-Jetson%20Nano-76B900?logo=nvidia&logoColor=white)
![ESP32](https://img.shields.io/badge/DAQ-ESP32%20%40%203%20kHz-E7352C?logo=espressif&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

Undergraduate Thesis (*Tugas Akhir — EE234899*), Department of Electrical Engineering, **Institut Teknologi Sepuluh Nopember (ITS)**, Surabaya, Indonesia (2026).

> **Title:** *Arc Fault Detection in Low-Voltage Electrical Distribution Systems Using a Microprocessor-Based ResNet-50 CNN with Multidomain Current Signal Analysis*

---

## Overview & Motivation

Series arc faults in low-voltage distribution networks produce small current magnitudes that frequently evade conventional Miniature Circuit Breakers (MCBs). At the same time, modern non-linear loads (SMPS, dimmers, inverters) generate high-frequency harmonics that cause conventional threshold-based Arc Fault Circuit Interrupters (AFCIs) to suffer from **nuisance tripping**.

This project implements a complete **end-to-end Edge AI protection prototype** — from custom analog signal-conditioning hardware and 3 kHz ESP32 acquisition to real-time spectrogram classification on an **NVIDIA Jetson Nano** accelerated with **TensorRT FP16**.

---

## System Architecture

### 1. Hardware Data Acquisition (DAQ)
```text
AC Load Current
  └─► Split-Core CT (SCT-013 / YHDC HSTS016L)
        └─► Voltage Divider (10 kΩ / 15 kΩ) & Bias Conditioning (≤ 3.0 V)
              └─► 1st-Order Passive RC Anti-Aliasing LPF (~265.26 Hz, C = 100 nF)
                    └─► External 10-bit ADC (MCP3008 via SPI)
                          └─► ESP32 Hardware Timer Interrupt @ 3,000 Hz
                                └─► Binary Serial Stream [0xAA][0xBB][Hi][Lo] → Jetson Nano
```

Two ESP32 firmware variants are included:
- `firmware/esp32_daq_binary/esp32_daq_binary.ino`: 4-byte framed binary stream (`0xAA 0xBB` sync header) for robust Linux/Jetson Nano serial ingestion at 115,200 baud.
- `firmware/esp32_daq_ascii/esp32_daq_ascii.ino`: ASCII integer stream at 250,000 baud for desktop debugging.

### 2. Dual-Path Asynchronous Software & Logical Gatekeeper
To keep the real-time oscilloscope UI responsive while running deep learning on constrained edge hardware, the Flask + SocketIO server decouples processing into two independent paths:
- **Visualization Path** (`300`-sample batches, 10 Hz updates): DC detrending → 800 Hz Butterworth LPF → True AC RMS → 100 Hz visual smoothing → WebSocket push.
- **AI Inference Path** (`2048`-sample window, `1024`-sample stride): Preserves high-frequency broadband arcing signatures (no 100 Hz LPF) and runs a two-stage **Gatekeeper** before invoking the GPU:
  1. **Idle Detector**: Bypasses inference when load current is below threshold (`IDLE / NO LOAD`).
  2. **Dynamic Normal Bypass**: Evaluates RMS stability (`Delta RMS`) so steady-state loads bypass expensive ResNet-50 execution until a transient occurs.

<p align="center">
  <img src="docs/images/web_pipeline.png" alt="Real-time web visualization pipeline" width="46%">
</p>

### 3. Signal-to-Image (STFT) & ResNet-50 Classifier
- **STFT Spectrogram**: `window="hamming"`, `nperseg=256`, `noverlap=192` (75% overlap), `nfft=1024` → clipped to absolute `[-50 dB, +20 dB]` → `uint8` → CLAHE (`clipLimit=2.0`, `8×8`) → `COLORMAP_JET` → resized to `224×224×3` RGB.
- **Three Operational Classes**:
  - **Normal**: Strong fundamental 50 Hz ridge with dark-blue high-frequency background.
  - **Switching**: Sharp vertical broadband transient stripe decaying exponentially within ~40 ms.
  - **Arcing**: Persistent, stochastic broadband high-frequency "noise cloud" across the time axis.
- **Two-Phase Fine-Tuning**: ImageNet-pretrained ResNet-50 base → `GlobalAveragePooling2D` → `Dense(256, ReLU, L2=1e-4)` → `Dropout(0.5)` → `Dense(3, Softmax)`.
  - **Phase 1 (Epochs 1–20)**: Frozen ResNet-50 backbone, `lr = 1e-4`.
  - **Phase 2 (Epochs 21–100)**: Unfrozen `conv5_block1_0_conv` onward, `lr = 1e-5`.
- **Edge Acceleration**: Exported to ONNX and compiled with **NVIDIA TensorRT (FP16)** with layer fusion via `src/build_tensorrt_engine.py`.

<p align="center">
  <img src="docs/images/resnet50_architecture.png" alt="Modified ResNet-50 Architecture" width="42%">
</p>

---

## Key Results

| Metric | Value | Notes |
| --- | --- | --- |
| **Empirical Load Range Accuracy** | **94.4% – 100%** | Tested across 400 W – 1300 W resistive & distorted loads (THD 10% – 40%) |
| **True Held-Out Test Set (V6.1)** | **98.0% (98 / 100)** | Raw, unaugmented holdout: Arcing 36/38, Normal 36/36, Switching 26/26 |
| **Arcing False Positive Rate (FPR)** | **0%** | Zero Normal or Switching events misclassified as Arcing on V6.1 holdout & peak load tests |
| **Core Inference Latency** | **5.26 ms** | TensorRT FP16 engine on NVIDIA Jetson Nano |

<p align="center">
  <img src="docs/images/learning_curve_v6_1.png" alt="Two-Phase Fine-Tuning Learning Curves" width="90%">
</p>

<p align="center">
  <img src="docs/images/confusion_matrix_v6_1_test.png" alt="Confusion Matrix on True Held-Out Test Set (V6.1)" width="58%">
</p>

---

## Repository Structure

```text
arc-fault-detection-resnet50/
├── docs/
│   ├── TA_Ahmad_Rizky_Final.pdf         # Full undergraduate thesis (Bahasa Indonesia + English abstract)
│   ├── Prosiding_TA_Ahmad_Rizky.pdf     # Conference proceedings paper (ITS HIMATEKTRO 2026)
│   └── images/                          # Verified architecture diagrams & evaluation plots
├── src/
│   ├── data_pipeline.py                 # V6.2 leakage-free split, linear shift augmentation & STFT generator
│   ├── train_resnet50.py                # Two-Phase Fine-Tuning training script (ResNet-50, 3-class)
│   ├── evaluate_batch.py                # Batch CSV/Excel evaluator with confusion matrix & reports
│   ├── build_tensorrt_engine.py         # ONNX → NVIDIA TensorRT FP16 engine builder
│   ├── visualize_pipeline.py            # 3×3 empirical signal-transformation visualizer
│   └── edge_deployment/
│       ├── app_jetson.py                # Jetson Nano real-time Flask-SocketIO server (binary serial)
│       ├── app_desktop.py               # Desktop Flask-SocketIO server with CSV/PNG data logger
│       └── templates/index.html         # Live oscilloscope & AI confidence web dashboard
├── firmware/
│   ├── esp32_daq_binary/                # ESP32 3 kHz timer-interrupt DAQ (4-byte framed binary stream)
│   └── esp32_daq_ascii/                 # ESP32 3 kHz timer-interrupt DAQ (ASCII stream)
├── hardware/
│   ├── kicad_pcb/                       # KiCad schematic & PCB layout files
│   ├── proteus/                         # Proteus simulation & wiring projects
│   └── fritzing/                        # Fritzing wiring diagram
├── models/                              # README + download instructions (weights in Release v1.0.0)
├── data/                                # Dataset documentation & preprocessing guide
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Install Dependencies
```bash
git clone https://github.com/Ahmadbsa1030/arc-fault-detection-resnet50.git
cd arc-fault-detection-resnet50
pip install -r requirements.txt
```

### 2. Download Pretrained Models
Download `ResNet50_ArcFault_V6_1.h5` and `ResNet50_ArcFault_V6_1.onnx` from [**GitHub Releases (v1.0.0)**](https://github.com/Ahmadbsa1030/arc-fault-detection-resnet50/releases/tag/v1.0.0) and place them in `models/`.

### 3. Build Dataset & Train (Optional)
```bash
python src/data_pipeline.py
python src/train_resnet50.py
```

### 4. Compile TensorRT FP16 Engine (on NVIDIA Jetson Nano)
```bash
python src/build_tensorrt_engine.py models/ResNet50_ArcFault_V6_1.onnx models/ResNet50_ArcFault_V6_1.engine
```

### 5. Run Real-Time Detection Dashboard
- **On NVIDIA Jetson Nano (Linux):**
  ```bash
  export AFCI_SERIAL_PORT=/dev/ttyUSB0
  export AFCI_MODEL_PATH=models/ResNet50_ArcFault_V6_1.h5
  python src/edge_deployment/app_jetson.py
  ```
- **On Desktop (Windows/Linux):**
  ```bash
  export AFCI_SERIAL_PORT=COM7
  export AFCI_MODEL_PATH=models/ResNet50_ArcFault_V6_1.h5
  python src/edge_deployment/app_desktop.py
  ```

---

## Thesis & Publication

- 📄 **[Full Undergraduate Thesis (PDF)](docs/TA_Ahmad_Rizky_Final.pdf)** — *EE234899, Institut Teknologi Sepuluh Nopember, June 2026*
- 📑 **[Seminar Proceedings Paper (PDF)](docs/Prosiding_TA_Ahmad_Rizky.pdf)** — *Prosiding Seminar Tugas Akhir 134, Departemen Teknik Elektro, HIMATEKTRO ITS (2026)*

---

## Author & Acknowledgments

- **Author:** Ahmad Rizky (NRP 5022221192) — [LinkedIn](https://www.linkedin.com/in/ahmadrizky-ee/) · [GitHub](https://github.com/Ahmadbsa1030)
- **Advisor:** Dimas Anton Asfani, S.T., M.T., Ph.D.
- **Co-Advisor:** Dr. I Gusti Ngurah Satriyadi Hernanda, S.T., M.T.
- **Institution:** Department of Electrical Engineering, Faculty of Intelligent Electrical and Informatics Technology (FTEIC), Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.

## Citation

```bibtex
@thesis{rizky2026arcfault,
  author  = {Ahmad Rizky},
  title   = {Arc Fault Detection in Low-Voltage Electrical Distribution Systems Using a Microprocessor-Based ResNet-50 CNN with Multidomain Current Signal Analysis},
  school  = {Institut Teknologi Sepuluh Nopember (ITS)},
  year    = {2026},
  address = {Surabaya, Indonesia},
  note    = {Undergraduate Thesis, EE234899, Department of Electrical Engineering}
}
```

## License

This project is released under the [MIT License](LICENSE).
