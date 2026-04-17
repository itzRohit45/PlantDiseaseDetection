"""
ml/model.py
===========
Keras model builders for the Plant Disease Detection System.
  1. build_custom_cnn     — Simple CNN baseline (analogous to paper's SVM)
  2. build_efficientnet   — EfficientNetB3 transfer learning (production model)
  3. prepare_finetuning   — Phase 2 fine-tuning setup
  4. get_model_summary    — Returns model summary as a string
"""

import io
import logging
from typing import Optional

import tensorflow as tf
from tensorflow.keras import layers, Model, Sequential
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.metrics import TopKCategoricalAccuracy

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Custom CNN — Baseline
# ---------------------------------------------------------------------------

def build_custom_cnn(num_classes: int = 38) -> tf.keras.Model:
    """
    Build a simple 4-block CNN baseline for comparison with the paper's SVM.

    Architecture
    ------------
    Input: 224 x 224 x 3
    Block 1-4: Conv2D(n) → BatchNorm → ReLU → MaxPool2D
    GlobalAveragePooling2D → Dense(512, ReLU) → Dropout(0.5) → Dense(num_classes, softmax)
    Channel sizes: 32, 64, 128, 256

    Parameters
    ----------
    num_classes : int
        Number of output disease/healthy classes. Default 38.

    Returns
    -------
    Compiled tf.keras.Model
    """
    channel_sizes = [32, 64, 128, 256]

    model = Sequential(name="PlantDisease_CustomCNN")
    model.add(layers.Input(shape=(224, 224, 3)))

    for n_filters in channel_sizes:
        model.add(layers.Conv2D(n_filters, (3, 3), padding="same", use_bias=False))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling2D((2, 2)))

    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(512, activation="relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss=CategoricalCrossentropy(label_smoothing=0.1),
        metrics=[
            "accuracy",
            TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
    logger.info("Custom CNN built — %d params", model.count_params())
    return model


# ---------------------------------------------------------------------------
# 2. EfficientNetB3 — Production Transfer Learning Model
# ---------------------------------------------------------------------------

def build_efficientnet(num_classes: int = 38) -> tf.keras.Model:
    """
    Build an EfficientNetB3-based plant disease classifier.

    Phase 1 — only the custom head is trainable; the EfficientNetB3
    backbone is frozen. This avoids destroying pretrained ImageNet
    weights before the head has converged.

    Architecture (custom head)
    --------------------------
    EfficientNetB3 (frozen) → GlobalAveragePooling2D
    → Dense(512, ReLU) → BatchNorm → Dropout(0.4)
    → Dense(256, ReLU) → Dropout(0.3)
    → Dense(num_classes, softmax)

    Parameters
    ----------
    num_classes : int
        Number of output classes. Default 38.

    Returns
    -------
    Compiled tf.keras.Model ready for Phase 1 training.
    """
    # Load EfficientNetB3 backbone WITHOUT top classification layer
    base = EfficientNetB3(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )

    # Freeze all backbone layers for Phase 1
    base.trainable = False

    # Custom classification head
    inputs = base.input
    x = base.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(512, activation="relu", name="dense_512")(x)
    x = layers.BatchNormalization(name="bn_head")(x)
    x = layers.Dropout(0.4, name="dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name="PlantDisease_EfficientNetB3")

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss=CategoricalCrossentropy(label_smoothing=0.1),
        metrics=[
            "accuracy",
            TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
    trainable = sum(1 for l in model.layers if l.trainable)
    total = len(model.layers)
    logger.info(
        "EfficientNetB3 built — %d total layers, %d trainable (Phase 1 head only)",
        total, trainable,
    )
    return model


# ---------------------------------------------------------------------------
# 3. prepare_finetuning — Phase 2
# ---------------------------------------------------------------------------

def prepare_finetuning(model: tf.keras.Model) -> tf.keras.Model:
    """
    Prepare an EfficientNetB3 model for Phase 2 fine-tuning.

    Unfreezes the last 30 layers of the EfficientNetB3 backbone for
    careful domain adaptation at a 100x lower learning rate (1e-5).
    All earlier backbone layers remain frozen to prevent catastrophic
    forgetting of low-level ImageNet texture features.

    Parameters
    ----------
    model : tf.keras.Model
        The Phase 1 trained model (head already converged).

    Returns
    -------
    Recompiled tf.keras.Model ready for Phase 2 training.
    """
    # Find the EfficientNetB3 base model inside the functional model
    base_model: Optional[tf.keras.Model] = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "efficientnet" in layer.name.lower():
            base_model = layer
            break

    if base_model is None:
        raise ValueError(
            "Could not locate EfficientNetB3 base inside the provided model. "
            "Ensure build_efficientnet() was used to construct it."
        )

    # First freeze everything
    base_model.trainable = True
    for layer in base_model.layers:
        layer.trainable = False

    # Then unfreeze last 30 layers
    for layer in base_model.layers[-30:]:
        layer.trainable = True

    unfrozen = sum(1 for l in base_model.layers if l.trainable)
    logger.info(
        "Phase 2: unfrozen last 30 layers of EfficientNetB3 base (%d of %d layers)",
        unfrozen, len(base_model.layers),
    )

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss=CategoricalCrossentropy(label_smoothing=0.1),
        metrics=[
            "accuracy",
            TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
    return model


# ---------------------------------------------------------------------------
# 4. Utility — get_model_summary
# ---------------------------------------------------------------------------

def get_model_summary(model: tf.keras.Model) -> str:
    """
    Capture and return the Keras model.summary() output as a string.

    Parameters
    ----------
    model : tf.keras.Model

    Returns
    -------
    str — complete summary text
    """
    buf = io.StringIO()

    def _print_fn(line):
        buf.write(line + "\n")

    model.summary(print_fn=_print_fn)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    print("Building Custom CNN …")
    cnn = build_custom_cnn(num_classes=38)
    print(get_model_summary(cnn)[:500])

    print("\nBuilding EfficientNetB3 (Phase 1) …")
    eff = build_efficientnet(num_classes=38)
    print(get_model_summary(eff)[:500])

    print("\nPreparing Phase 2 fine-tuning …")
    eff2 = prepare_finetuning(eff)
    trainable = sum(1 for l in eff2.layers if l.trainable)
    print(f"Trainable layers after fine-tune setup: {trainable}")
