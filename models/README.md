# Pretrained Models

Model weights exceed GitHub's standard repository file-size limit and are hosted in **GitHub Releases (`v1.0.0`)**:

👉 **[Download from Release v1.0.0](https://github.com/Ahmadbsa1030/arc-fault-detection-resnet50/releases/tag/v1.0.0)**

| File | Format | Size | Description |
| --- | --- | --- | --- |
| `ResNet50_ArcFault_V6_1.h5` | Keras / TensorFlow HDF5 | ~189 MB | Final 3-class model (`ARCING`, `NORMAL`, `SWITCHING`) trained with Two-Phase Fine-Tuning on `224×224` STFT spectrograms (`[-50, +20] dB`, CLAHE, JET). |
| `ResNet50_ArcFault_V6_1.onnx` | ONNX | ~92 MB | Exported computation graph ready for NVIDIA TensorRT FP16 compilation (`src/build_tensorrt_engine.py`) or ONNX Runtime deployment. |

## Setup

Place downloaded model files directly in this `models/` directory:

```text
models/
├── README.md
├── ResNet50_ArcFault_V6_1.h5
└── ResNet50_ArcFault_V6_1.onnx
```

All scripts read `models/ResNet50_ArcFault_V6_1.h5` by default and can be overridden with the `AFCI_MODEL_PATH` environment variable.
