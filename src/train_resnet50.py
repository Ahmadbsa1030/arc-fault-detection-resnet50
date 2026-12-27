"""
================================================================================
  train_v6_1.py  —  AFCI ResNet-50  Physics-Aware Training Pipeline  V6.1
================================================================================
  PERUBAHAN UTAMA dari V6.0
  --------------------------
  V6.0  : Evaluasi pada val_ds yang BERASAL DARI augmented copies
           → akurasi 100% tidak bisa dipercaya (data leakage).

  V6.1  : Dua-tahap evaluasi yang jujur:

      [A] Validation set (in-training)
          Sumber  : 20% dari AFCI_Dataset_3Class_TRAIN/ (augmented)
          Fungsi  : Monitor training, early stopping, LR scheduling.
                    BUKAN untuk klaim akurasi akhir di thesis.

      [B] Test set (final evaluation)  ← BARU
          Sumber  : AFCI_Dataset_3Class_TEST/ (raw, tidak pernah diaugment)
          Fungsi  : True held-out evaluation — angka INI yang dilaporkan
                    sebagai performa model di thesis.
          Size    : ~20 sampel/kelas (kecil tapi jujur).

  Catatan Thesis
  --------------
  Laporkan dua baris di tabel hasil:
      Val Accuracy  (augmented) : ~100%   ← artifact augmentasi, bukan klaim
      Test Accuracy (held-out)  : XX%     ← angka yang valid untuk thesis

  Dataset     : AFCI_Dataset_3Class_TRAIN/  (6 000 PNG augmented)
  Test Set    : AFCI_Dataset_3Class_TEST/   (~60 PNG raw)
  Model       : ResNet-50 ImageNet pretrained

  Outputs
  -------
      ResNet50_ArcFault_V6_1_Phase1.h5
      ResNet50_ArcFault_V6_1.h5
      DIAGNOSA_CONFUSION_MATRIX_V6_1_VAL.png   ← dari val set (augmented)
      DIAGNOSA_CONFUSION_MATRIX_V6_1_TEST.png  ← dari test set (held-out) ★
      DIAGNOSA_LEARNING_CURVE_V6_1.png
================================================================================
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# ==============================================================================
#  1. REPRODUCIBILITY
# ==============================================================================

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ==============================================================================
#  2. CONFIGURATION
# ==============================================================================

# ── Paths ──────────────────────────────────────────────────────────────────────
# V6.1: Pisahkan TRAIN dan TEST path
TRAIN_DATA_DIR    = Path(os.environ.get("AFCI_TRAIN_DIR", "data/processed/train"))
TEST_DATA_DIR     = Path(os.environ.get("AFCI_TEST_DIR", "data/processed/test"))

PHASE1_SAVE_PATH  = os.environ.get("AFCI_PHASE1_MODEL", "models/ResNet50_ArcFault_V6_1_Phase1.h5")
MODEL_SAVE_PATH   = os.environ.get("AFCI_FINAL_MODEL", "models/ResNet50_ArcFault_V6_1.h5")
Path(PHASE1_SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)
Path(MODEL_SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)

# ── Image / batch ──────────────────────────────────────────────────────────────
IMG_SIZE         = (224, 224)
BATCH_SIZE       = 32
NUM_CLASSES      = 3
VALIDATION_SPLIT = 0.20   # dari TRAIN set (augmented) — untuk monitor training

# ── Model head ─────────────────────────────────────────────────────────────────
DROPOUT_RATE  = 0.5
DENSE_UNITS   = 256
L2_LAMBDA     = 1e-4

# ── Phase 1 ────────────────────────────────────────────────────────────────────
PHASE1_EPOCHS = 20
PHASE1_LR     = 1e-4

# ── Phase 2 ────────────────────────────────────────────────────────────────────
PHASE2_EPOCHS       = 80
PHASE2_LR           = 1e-5
FINETUNE_FROM_LAYER = "conv5_block1_0_conv"



# ── Display labels ────────────────────────────────────────────────────────────
CLASS_NAMES: List[str] = ["ARCING (0)", "NORMAL (1)", "SWITCHING (2)"]




# ==============================================================================
#  4. DATA LOADING
# ==============================================================================

def build_train_val_datasets() -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    """
    Load TRAIN set dari TRAIN_DATA_DIR (augmented).
    Split 80/20 untuk training vs val (in-training monitoring).
    Val set di sini BUKAN evaluasi akhir — hanya untuk EarlyStopping.
    """
    common_kwargs = dict(
        directory        = str(TRAIN_DATA_DIR),
        image_size       = IMG_SIZE,
        batch_size       = BATCH_SIZE,
        seed             = SEED,
        label_mode       = "int",
        shuffle          = True,
        validation_split = VALIDATION_SPLIT,
    )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        subset="training", **common_kwargs
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        subset="validation", **common_kwargs
    )

    detected_classes = train_ds.class_names
    print(f"   ✓ Classes (alphabetical) : {detected_classes}")
    print(f"   ✓ Train batches          : {len(train_ds)}")
    print(f"   ✓ Val   batches          : {len(val_ds)}")
    print(f"   ⚠  Val set ini dari augmented copies — hanya untuk monitoring,")
    print(f"      BUKAN angka yang dilaporkan di thesis.")

    preprocess_fn = tf.keras.applications.resnet50.preprocess_input
    AUTOTUNE      = tf.data.AUTOTUNE

    train_ds = (
        train_ds
        .unbatch()
        .shuffle(buffer_size=3_000, seed=SEED, reshuffle_each_iteration=True)
        .batch(BATCH_SIZE)
        .map(lambda x, y: (preprocess_fn(tf.cast(x, tf.float32)), y),
             num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )

    val_ds = (
        val_ds
        .map(lambda x, y: (preprocess_fn(tf.cast(x, tf.float32)), y),
             num_parallel_calls=AUTOTUNE)
        .cache()
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds, detected_classes


def build_test_dataset() -> tf.data.Dataset:
    """
    V6.1 NEW: Load TRUE HELD-OUT test set dari TEST_DATA_DIR.
    Tidak ada augmentasi, tidak ada shuffling — evaluasi murni.
    Tidak ada validation_split — pakai semua sampel yang ada.
    """
    if not TEST_DATA_DIR.exists():
        raise FileNotFoundError(
            f"[ERROR] Test directory tidak ditemukan: {TEST_DATA_DIR}\n"
            f"Pastikan AFCI_Pipeline_v6_1.py sudah dijalankan lebih dulu."
        )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        directory  = str(TEST_DATA_DIR),
        image_size = IMG_SIZE,
        batch_size = BATCH_SIZE,
        seed       = SEED,
        label_mode = "int",
        shuffle    = False,   # jangan shuffle — urutan tidak penting untuk eval
    )

    n_test = sum(1 for _ in test_ds.unbatch())
    print(f"   ✓ True held-out test set : {n_test} images")
    print(f"   ✓ Classes               : {test_ds.class_names}")

    preprocess_fn = tf.keras.applications.resnet50.preprocess_input
    AUTOTUNE      = tf.data.AUTOTUNE

    test_ds = (
        test_ds
        .map(lambda x, y: (preprocess_fn(tf.cast(x, tf.float32)), y),
             num_parallel_calls=AUTOTUNE)
        .cache()
        .prefetch(AUTOTUNE)
    )

    return test_ds


# ==============================================================================
#  5. MODEL ARCHITECTURE  (tidak berubah dari V6.0)
# ==============================================================================

def build_model() -> Tuple[tf.keras.Model, tf.keras.Model]:
    inputs = tf.keras.Input(shape=(224, 224, 3), name="input_image")
    base_model = tf.keras.applications.ResNet50(
        weights="imagenet", include_top=False, input_shape=(224, 224, 3)
    )
    base_model.trainable = False
    x       = base_model(inputs, training=False)
    x       = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x       = tf.keras.layers.Dense(
        DENSE_UNITS, activation="relu",
        kernel_regularizer=tf.keras.regularizers.L2(L2_LAMBDA),
        name="dense_256"
    )(x)
    x       = tf.keras.layers.Dropout(DROPOUT_RATE, seed=SEED, name="dropout")(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", name="output_softmax")(x)
    model   = tf.keras.Model(inputs, outputs, name="ResNet50_ArcFault_V6_1")
    return model, base_model


# ==============================================================================
#  6. FINE-TUNING HELPER  (tidak berubah)
# ==============================================================================

def unfreeze_top_layers(base_model: tf.keras.Model) -> None:
    base_model.trainable = True
    found = False
    for layer in base_model.layers:
        if layer.name == FINETUNE_FROM_LAYER:
            found = True
        layer.trainable = found

    if not found:
        names = "\n".join(l.name for l in base_model.layers)
        raise ValueError(
            f"[ERROR] Layer '{FINETUNE_FROM_LAYER}' not found.\n{names}"
        )

    unfrozen = sum(1 for l in base_model.layers if l.trainable)
    frozen   = sum(1 for l in base_model.layers if not l.trainable)
    print(f"   ✓ Base layers unfrozen : {unfrozen}")
    print(f"   ✓ Base layers frozen   : {frozen}")


# ==============================================================================
#  7. CALLBACKS  (tidak berubah)
# ==============================================================================

def build_phase1_callbacks():
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=PHASE1_SAVE_PATH, monitor="val_loss",
            save_best_only=True, mode="min", verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5,
            restore_best_weights=True, verbose=1,
        ),
    ]


def build_phase2_callbacks():
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH, monitor="val_loss",
            save_best_only=True, mode="min", verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4,
            min_lr=1e-7, verbose=1,
        ),
    ]


# ==============================================================================
#  8. EVALUASI  (V6.1: dua mode — val set dan test set)
# ==============================================================================

def evaluate(
    model:       tf.keras.Model,
    dataset:     tf.data.Dataset,
    class_names: List[str],
    label:       str = "VALIDATION",    # "VALIDATION" atau "TEST (HELD-OUT)"
    save_suffix: str = "VAL",
) -> None:
    """
    Evaluasi model pada dataset yang diberikan.

    Parameters
    ----------
    label       : Label untuk print header (membedakan val vs test)
    save_suffix : Suffix untuk nama file PNG confusion matrix
    """
    print("\n" + "=" * 65)
    print(f"  EVALUATION — {label}")
    if "TEST" in label:
        print("  ★ Ini adalah angka yang valid untuk dilaporkan di thesis.")
    else:
        print("  ⚠  Ini dari augmented val set — hanya untuk referensi.")
    print("=" * 65)

    y_true_list: List[int] = []
    y_pred_list: List[int] = []

    for x_batch, y_batch in dataset:
        probs   = model.predict(x_batch, verbose=0)
        y_preds = np.argmax(probs, axis=1)
        y_true_list.extend(y_batch.numpy().tolist())
        y_pred_list.extend(y_preds.tolist())

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)

    print(f"\n📑  CLASSIFICATION REPORT — {label}")
    print("-" * 65)
    print(classification_report(y_true, y_pred,
                                 target_names=class_names, digits=4))

    cm = confusion_matrix(y_true, y_pred)

    # Safety metrics
    total_arcing  = cm[0, :].sum()
    arcing_missed = total_arcing - cm[0, 0]
    mar = arcing_missed / max(total_arcing, 1) * 100
    print(f"🔥  Missed-Arc Rate  : {arcing_missed}/{total_arcing}  ({mar:.2f}%)")
    if mar == 0.0:
        print("    ✅  ZERO missed arcs.")
    else:
        print("    ❌  CRITICAL — missed arcs present.")

    normal_as_arcing    = cm[1, 0]
    switching_as_arcing = cm[2, 0]
    total_non_arcing    = cm[1, :].sum() + cm[2, :].sum()
    false_trips         = normal_as_arcing + switching_as_arcing
    ftr = false_trips / max(total_non_arcing, 1) * 100
    print(f"⚡  False-Trip Rate  : {false_trips}/{total_non_arcing}  ({ftr:.2f}%)")
    print(f"    ├─ NORMAL    → ARCING : {normal_as_arcing}")
    print(f"    └─ SWITCHING → ARCING : {switching_as_arcing}")

    # Confusion Matrix plot
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor="grey", ax=ax,
    )

    # Judul berbeda untuk val vs test
    if "TEST" in label:
        title = (
            "Confusion Matrix — ResNet-50 AFCI V6.1\n"
            "★ TRUE HELD-OUT TEST SET (raw, no augmentation)"
        )
    else:
        title = (
            "Confusion Matrix — ResNet-50 AFCI V6.1\n"
            "Validation Set (augmented) — monitoring only"
        )

    ax.set_title(title, fontsize=12, pad=12)
    ax.set_ylabel("True Label",      fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)
    plt.tight_layout()

    save_path = f"DIAGNOSA_CONFUSION_MATRIX_V6_1_{save_suffix}.png"
    plt.savefig(save_path, dpi=300)
    print(f"\n📸  Confusion Matrix → {save_path}")


# ==============================================================================
#  9. LEARNING CURVE PLOT  (tidak berubah)
# ==============================================================================

def plot_learning_curves(history1, history2) -> None:
    train_loss = history1.history["loss"]     + history2.history["loss"]
    val_loss   = history1.history["val_loss"] + history2.history["val_loss"]
    train_acc  = history1.history["accuracy"] + history2.history["accuracy"]
    val_acc    = history1.history["val_accuracy"] + history2.history["val_accuracy"]

    boundary     = len(history1.history["loss"])
    epochs_range = range(1, len(train_loss) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(epochs_range, train_loss, label="Train Loss", color="steelblue", linewidth=2)
    ax1.plot(epochs_range, val_loss,   label="Val Loss",   color="tomato", linestyle="--", linewidth=2)
    ax1.axvline(boundary, color="gold", linestyle=":", linewidth=2,
                label=f"Phase 2 start (epoch {boundary})")
    ax1.set_title("Model Loss"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(True, linestyle=":", alpha=0.7)

    ax2.plot(epochs_range, train_acc, label="Train Acc", color="steelblue", linewidth=2)
    ax2.plot(epochs_range, val_acc,   label="Val Acc",   color="tomato", linestyle="--", linewidth=2)
    ax2.axvline(boundary, color="gold", linestyle=":", linewidth=2,
                label=f"Phase 2 start (epoch {boundary})")
    ax2.set_title("Model Accuracy"); ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.legend(); ax2.grid(True, linestyle=":", alpha=0.7)

    plt.suptitle(
        "ResNet-50 AFCI V6.1 — Two-Phase Fine-Tuning Learning Curves\n"
        "(Phase 1: frozen base  |  Phase 2: conv5 unfrozen)",
        fontsize=12, y=1.02,
    )
    plt.tight_layout()
    plt.savefig("DIAGNOSA_LEARNING_CURVE_V6_1.png", dpi=300, bbox_inches="tight")
    print("📸  Learning Curves   → DIAGNOSA_LEARNING_CURVE_V6_1.png")


# ==============================================================================
#  10. MAIN PIPELINE
# ==============================================================================

def main() -> None:
    print("=" * 65)
    print("🚀  RESNET-50 AFCI V6.1  —  HOLDOUT-AWARE TRAINING PIPELINE")
    print("    Split-before-augment Edition")
    print("=" * 65)

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"   ✓ GPU detected : {[g.name for g in gpus]}")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    else:
        print("   ⚠  No GPU detected — running on CPU.")

    # ── Data ─────────────────────────────────────────────────────────────────
    print(f"\n📂  Loading TRAIN dataset from : {TRAIN_DATA_DIR}")
    train_ds, val_ds, detected_classes = build_train_val_datasets()

    print(f"\n📂  Loading TEST dataset from  : {TEST_DATA_DIR}")
    test_ds = build_test_dataset()

    # ── Model ────────────────────────────────────────────────────────────────
    print("\n🏗️   Building ResNet-50 V6.1 model ...")
    model, base_model = build_model()

    def _param_count(weights):
        return sum(int(tf.size(w).numpy()) for w in weights)

    print(f"   ✓ Trainable params     : {_param_count(model.trainable_weights):,}")
    print(f"   ✓ Non-trainable params : {_param_count(model.non_trainable_weights):,}")

    # =========================================================================
    #  PHASE 1
    # =========================================================================
    print("\n" + "=" * 65)
    print("  PHASE 1 — FEATURE EXTRACTION")
    print(f"  Epochs : {PHASE1_EPOCHS}   |   LR : {PHASE1_LR}")
    print("=" * 65 + "\n")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history1 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=PHASE1_EPOCHS, callbacks=build_phase1_callbacks(), verbose=1,
    )
    print(f"\n✅  Phase 1 complete → {PHASE1_SAVE_PATH}")

    # =========================================================================
    #  PHASE 2
    # =========================================================================
    print("\n" + "=" * 65)
    print("  PHASE 2 — DOMAIN ADAPTATION")
    print(f"  Epochs : up to {PHASE2_EPOCHS}  |  LR : {PHASE2_LR}")
    print("=" * 65 + "\n")

    unfreeze_top_layers(base_model)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE2_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history2 = model.fit(
        train_ds, validation_data=val_ds,
        epochs=PHASE2_EPOCHS, callbacks=build_phase2_callbacks(), verbose=1,
    )
    print(f"\n✅  Phase 2 complete → {MODEL_SAVE_PATH}")

    # =========================================================================
    #  EVALUASI — Val set (referensi) + Test set (klaim utama thesis)
    # =========================================================================

    # A: Val set — augmented, hanya referensi
    evaluate(
        model, val_ds, CLASS_NAMES,
        label="VALIDATION SET (augmented — monitoring only)",
        save_suffix="VAL",
    )

    # B: True held-out test set — INI yang dilaporkan di thesis
    evaluate(
        model, test_ds, CLASS_NAMES,
        label="TEST SET — TRUE HELD-OUT ★",
        save_suffix="TEST",
    )

    plot_learning_curves(history1, history2)

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("✅  Full V6.1 pipeline complete.")
    print(f"\n   UNTUK THESIS — laporkan angka dari:")
    print(f"   ★ DIAGNOSA_CONFUSION_MATRIX_V6_1_TEST.png  (held-out test set)")
    print(f"\n   JANGAN klaim angka dari:")
    print(f"   ⚠  DIAGNOSA_CONFUSION_MATRIX_V6_1_VAL.png  (augmented val set)")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()