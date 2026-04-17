"""
ml/train.py
===========
Two-phase training pipeline for EfficientNetB3 on PlantVillage dataset.

Workflow:
  1. DIPDatasetBuilder.preprocess_and_cache — run DIP pipeline once, cache .npy
  2. DIPDatasetBuilder.build_tf_dataset    — load cached arrays as tf.data.Dataset
  3. Phase 1  — train frozen EfficientNetB3 head (10 epochs)
  4. Phase 2  — fine-tune last-30 layers (40 epochs)

NOTE: Training is intended to run on Kaggle GPU.
      Download the notebook output (efficientnet_plant_disease.h5 +
      class_indices.json) and place in ./models/ for backend use.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras import layers as KL
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

from preprocessing import DIPPipeline
from model import build_efficientnet, prepare_finetuning

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = Path(os.getenv("DATA_DIR", "../data/PlantVillage"))
TRAIN_DIR = DATA_DIR / "train"
VALID_DIR = DATA_DIR / "valid"
CACHE_DIR = Path(os.getenv("CACHE_DIR", "../data/cache"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "../models"))

BATCH_SIZE = 32
IMG_SIZE = (224, 224)
NUM_CLASSES = 38
PHASE1_EPOCHS = 10
PHASE2_EPOCHS = 40

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

class DIPDatasetBuilder:
    """
    Handles preprocessing and caching of the PlantVillage dataset via the
    DIPPipeline. Once cached, datasets are loaded instantly as numpy arrays.
    """

    def __init__(self, pipeline: DIPPipeline):
        self.pipeline = pipeline

    def preprocess_and_cache(
        self,
        data_dir: Path,
        cache_dir: Path,
    ) -> Tuple[List[str], List[int], List[str]]:
        """
        Walk data_dir, run DIPPipeline on each image, save model_input as .npy.
        Skips already-cached files so the process is fully resume-safe.

        Parameters
        ----------
        data_dir  : Path — root directory with one sub-folder per class
        cache_dir : Path — mirrored directory structure for .npy files

        Returns
        -------
        (file_paths, labels, class_names)
            file_paths : list of .npy file paths
            labels     : list of integer class indices (same order)
            class_names: sorted list of class directory names
        """
        class_names = sorted(
            d.name for d in data_dir.iterdir() if d.is_dir()
        )
        class_to_idx = {name: idx for idx, name in enumerate(class_names)}

        total = skipped = processed = errors = 0
        file_paths: List[str] = []
        labels: List[int] = []

        logger.info("Scanning %s for images …", data_dir)

        for class_name in class_names:
            class_dir = data_dir / class_name
            cache_class_dir = cache_dir / class_name
            cache_class_dir.mkdir(parents=True, exist_ok=True)

            image_files = [
                f for f in class_dir.iterdir()
                if f.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
            total += len(image_files)

            for img_path in tqdm(image_files, desc=class_name, leave=False):
                npy_path = cache_class_dir / (img_path.stem + ".npy")

                if npy_path.exists():
                    skipped += 1
                    file_paths.append(str(npy_path))
                    labels.append(class_to_idx[class_name])
                    continue

                try:
                    result = self.pipeline.run(str(img_path))
                    model_input = result["model_input"]  # (224, 224, 3) float32
                    np.save(str(npy_path), model_input)
                    file_paths.append(str(npy_path))
                    labels.append(class_to_idx[class_name])
                    processed += 1
                except Exception as exc:
                    logger.warning("Failed to process %s: %s", img_path, exc)
                    errors += 1

        logger.info(
            "Cache complete — total=%d, skipped=%d, processed=%d, errors=%d",
            total, skipped, processed, errors,
        )
        return file_paths, labels, class_names

    def build_tf_dataset(
        self,
        file_paths: List[str],
        labels: List[int],
        num_classes: int,
        augment: bool = False,
        batch_size: int = BATCH_SIZE,
    ) -> tf.data.Dataset:
        """
        Build a tf.data.Dataset from cached .npy files.

        Parameters
        ----------
        file_paths  : list of absolute .npy paths
        labels      : integer class index per path
        num_classes : total number of classes (for one-hot encoding)
        augment     : if True, apply random data augmentation
        batch_size  : mini-batch size

        Returns
        -------
        tf.data.Dataset of (image, one_hot_label) tuples
        """
        file_paths_t = tf.constant(file_paths, dtype=tf.string)
        labels_oh = tf.keras.utils.to_categorical(labels, num_classes=num_classes)
        labels_t = tf.constant(labels_oh, dtype=tf.float32)

        def _load_npy(path_tensor, label):
            img = tf.numpy_function(
                lambda p: np.load(p.decode("utf-8")).astype(np.float32),
                [path_tensor],
                tf.float32,
            )
            img.set_shape((224, 224, 3))
            return img, label

        ds = tf.data.Dataset.from_tensor_slices((file_paths_t, labels_t))
        ds = ds.map(_load_npy, num_parallel_calls=tf.data.AUTOTUNE)

        if augment:
            aug_model = _build_augmentation_model()
            ds = ds.map(
                lambda img, lbl: (aug_model(img, training=True), lbl),
                num_parallel_calls=tf.data.AUTOTUNE,
            )

        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return ds


# ---------------------------------------------------------------------------
# Data Augmentation
# ---------------------------------------------------------------------------

def _build_augmentation_model() -> tf.keras.Sequential:
    """
    Return a Keras Sequential augmentation pipeline tuned for leaf images.

    Rationale for each augmentation:
    - RandomFlip H+V  : leaves can appear in any orientation
    - RandomRotation 0.3 : camera angle is arbitrary in the field
    - RandomZoom 0.2  : zoom variation mimics different shooting distances
    - RandomContrast 0.2 : illumination varies across field conditions
    - RandomBrightness 0.2: time-of-day lighting differences
    - RandomTranslation 0.1: leaf is not always centred in the frame
    """
    return Sequential(
        [
            KL.RandomFlip("horizontal_and_vertical"),
            KL.RandomRotation(0.3),
            KL.RandomZoom(0.2),
            KL.RandomContrast(0.2),
            KL.RandomBrightness(0.2),
            KL.RandomTranslation(height_factor=0.1, width_factor=0.1),
        ],
        name="augmentation",
    )


# ---------------------------------------------------------------------------
# Class weights
# ---------------------------------------------------------------------------

def compute_weights(labels: List[int], num_classes: int) -> Dict[int, float]:
    """
    Compute balanced class weights using sklearn.

    PlantVillage has significant class imbalance — some crops have only one
    class (e.g. Blueberry healthy) while Tomato alone has 10 classes each
    containing 1000s of images. Without balancing, the model over-predicts
    majority classes (Tomato) and ignores minority classes (Raspberry).

    Parameters
    ----------
    labels      : list of integer labels for all training samples
    num_classes : total class count (used to enumerate all classes 0..n-1)

    Returns
    -------
    dict mapping class_index (int) → weight (float)
    """
    classes = np.arange(num_classes)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=np.array(labels),
    )
    return {int(i): float(w) for i, w in enumerate(weights)}


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------

def get_callbacks(model_dir: Path, phase: int):
    """
    Return standard training callbacks.

    Parameters
    ----------
    model_dir : Path — where to save checkpoints and logs
    phase     : int  — 1 or 2 (used in file names)

    Returns
    -------
    list of tf.keras.callbacks.Callback
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir = model_dir / f"logs/phase{phase}"
    log_dir.mkdir(parents=True, exist_ok=True)

    return [
        EarlyStopping(
            monitor="val_accuracy",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(model_dir / f"best_efficientnet_phase{phase}.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
        TensorBoard(
            log_dir=str(log_dir),
            histogram_freq=0,
            update_freq="epoch",
        ),
        CSVLogger(
            filename=str(model_dir / f"training_log_phase{phase}.csv"),
            append=False,
        ),
    ]


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train():
    """
    End-to-end two-phase training pipeline.

    Steps
    -----
    1.  Build DIPPipeline and DIPDatasetBuilder
    2.  Preprocess and cache train + validation splits
    3.  Build tf.data.Datasets (train with augment, val without)
    4.  Save class_indices.json
    5.  Compute class weights
    6.  Phase 1: train frozen head (10 epochs)
    7.  Phase 2: fine-tune last 30 backbone layers (40 epochs)
    8.  Save final model
    9.  Save training history
    10. Print final metrics
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Instances ──────────────────────────────────────────────────────
    pipeline = DIPPipeline(target_size=IMG_SIZE)
    builder = DIPDatasetBuilder(pipeline)

    # ── 2. Preprocess and cache ───────────────────────────────────────────
    logger.info("=== Preprocessing TRAIN split ===")
    train_paths, train_labels, class_names = builder.preprocess_and_cache(
        TRAIN_DIR, CACHE_DIR / "train"
    )

    logger.info("=== Preprocessing VALID split ===")
    val_paths, val_labels, _ = builder.preprocess_and_cache(
        VALID_DIR, CACHE_DIR / "valid"
    )

    # ── 3. Build datasets ─────────────────────────────────────────────────
    logger.info("Building tf.data.Datasets …")
    train_ds = builder.build_tf_dataset(
        train_paths, train_labels, NUM_CLASSES, augment=True, batch_size=BATCH_SIZE
    )
    val_ds = builder.build_tf_dataset(
        val_paths, val_labels, NUM_CLASSES, augment=False, batch_size=BATCH_SIZE
    )

    # ── 4. Save class indices ─────────────────────────────────────────────
    class_indices = {str(idx): name for idx, name in enumerate(class_names)}
    with open(MODEL_DIR / "class_indices.json", "w") as f:
        json.dump(class_indices, f, indent=2)
    logger.info("Saved class_indices.json — %d classes", len(class_names))

    # ── 5. Class weights ──────────────────────────────────────────────────
    class_weights = compute_weights(train_labels, NUM_CLASSES)

    # ── 6. Phase 1 — Train Head ───────────────────────────────────────────
    logger.info("=== PHASE 1: Training Classification Head ===")
    model = build_efficientnet(num_classes=NUM_CLASSES)
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS,
        class_weight=class_weights,
        callbacks=get_callbacks(MODEL_DIR, phase=1),
        verbose=1,
    )

    # ── 7. Phase 2 — Fine-tune ────────────────────────────────────────────
    logger.info("=== PHASE 2: Fine-tuning EfficientNetB3 (last 30 layers) ===")
    model = prepare_finetuning(model)
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE2_EPOCHS,
        class_weight=class_weights,
        callbacks=get_callbacks(MODEL_DIR, phase=2),
        verbose=1,
    )

    # ── 8. Save final model ───────────────────────────────────────────────
    final_path = MODEL_DIR / "efficientnet_plant_disease.h5"
    model.save(str(final_path))
    logger.info("Final model saved → %s", final_path)

    # ── 9. Save training history ──────────────────────────────────────────
    history_combined = {
        "phase1": {k: [float(v) for v in vs] for k, vs in history1.history.items()},
        "phase2": {k: [float(v) for v in vs] for k, vs in history2.history.items()},
    }
    with open(MODEL_DIR / "training_history.json", "w") as f:
        json.dump(history_combined, f, indent=2)
    logger.info("Training history saved.")

    # ── 10. Final metrics ─────────────────────────────────────────────────
    val_acc = history2.history.get("val_accuracy", [0])[-1]
    val_top3 = history2.history.get("val_top3_accuracy", [0])[-1]
    logger.info("Final val_accuracy  = %.4f  (%.2f%%)", val_acc, val_acc * 100)
    logger.info("Final val_top3_acc  = %.4f  (%.2f%%)", val_top3, val_top3 * 100)

    print("\n" + "=" * 50)
    print(f"  Final Validation Accuracy : {val_acc * 100:.2f}%")
    print(f"  Final Validation Top-3    : {val_top3 * 100:.2f}%")
    print("=" * 50)
    print(f"  Model saved to : {final_path}")
    print("=" * 50)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
