"""
╔══════════════════════════════════════════════════════════════════╗
║  PlantGuard AI — Kaggle Training Notebook (v3 — FAST & CLEAN)   ║
║                                                                  ║
║  INSTRUCTIONS:                                                   ║
║  1. Create a new Kaggle Notebook                                 ║
║  2. Add "PlantVillage Dataset" (abdallahalidev) as input         ║
║  3. Enable GPU (Settings → Accelerator → GPU T4x2 or P100)      ║
║  4. Paste this entire file into cells (split at # %%)            ║
║  5. Run all cells (~2-3 hours total)                             ║
║  6. Download from /kaggle/working/:                              ║
║     • efficientnet_plant_disease.h5                              ║
║     • class_indices.json                                         ║
║                                                                  ║
║  v3: Removed broken tf.numpy_function DIP preprocessing.         ║
║  Uses EfficientNetB3-native preprocessing for correct training.  ║
║  DIP pipeline runs at inference time in the backend.             ║
╚══════════════════════════════════════════════════════════════════╝
"""

# %% — Cell 1: Install Dependencies
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "scikit-fuzzy", "scikit-image"])
print("✅ Dependencies installed")

# %% — Cell 2: Imports
import json
import os
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Sequential
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.callbacks import (
    CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.metrics import TopKCategoricalAccuracy
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")
print(f"TensorFlow: {tf.__version__}")
print(f"GPUs: {len(tf.config.list_physical_devices('GPU'))}")

# %% — Cell 3: Find Dataset
OUTPUT_DIR = Path("/kaggle/working")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
PHASE1_EPOCHS = 15
PHASE2_EPOCHS = 30
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# --- Find "color" folder (instant — no recursive scan) ---
DATA_ROOT = None
KNOWN_PATHS = [
    "/kaggle/input/plantvillage-dataset/color",
    "/kaggle/input/datasets/abdallahalidev/plantvillage-dataset/color",
    "/kaggle/input/plantvillage-dataset/plantvillage dataset/color",
    "/kaggle/input/plant-village/color",
]
for p in KNOWN_PATHS:
    if os.path.isdir(p):
        DATA_ROOT = Path(p)
        break

if DATA_ROOT is None:
    # Shallow search
    for entry in os.scandir("/kaggle/input"):
        if entry.is_dir():
            for sub in [entry.path, *[os.path.join(entry.path, d) for d in os.listdir(entry.path) if os.path.isdir(os.path.join(entry.path, d))]]:
                color = os.path.join(sub, "color")
                if os.path.isdir(color):
                    DATA_ROOT = Path(color)
                    break
            if DATA_ROOT:
                break

assert DATA_ROOT is not None, "❌ Cannot find 'color' folder. Set DATA_ROOT manually."

class_dirs = sorted([d for d in DATA_ROOT.iterdir() if d.is_dir()])
print(f"✅ Dataset: {DATA_ROOT}")
print(f"   Classes: {len(class_dirs)}")
print(f"   First 3: {[d.name for d in class_dirs[:3]]}")
print(f"   Last 3:  {[d.name for d in class_dirs[-3:]]}")

# %% — Cell 4: Load Dataset with Train/Val Split
print("\n" + "="*60)
print("STEP 1: Loading Dataset")
print("="*60)

train_ds = tf.keras.utils.image_dataset_from_directory(
    str(DATA_ROOT),
    validation_split=VALIDATION_SPLIT,
    subset="training",
    seed=RANDOM_SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    str(DATA_ROOT),
    validation_split=VALIDATION_SPLIT,
    subset="validation",
    seed=RANDOM_SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
print(f"Classes: {NUM_CLASSES}, Train batches: {len(train_ds)}, Val batches: {len(val_ds)}")

# Save class_indices.json
class_indices = {str(i): name for i, name in enumerate(class_names)}
with open(OUTPUT_DIR / "class_indices.json", "w") as f:
    json.dump(class_indices, f, indent=2)
print(f"✅ Saved class_indices.json")

# %% — Cell 5: Preprocessing & Augmentation
print("\n" + "="*60)
print("STEP 2: Setting up Preprocessing & Augmentation")
print("="*60)

# EfficientNet expects inputs preprocessed with its own preprocess_input
# which scales pixels to [-1, 1] range (not [0, 1])
def preprocess(images, labels):
    """Apply EfficientNet-native preprocessing: scale to [-1, 1]."""
    images = preprocess_input(images)  # [0,255] → [-1,1]
    return images, labels

# Augmentation (training only)
augmentation = Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.1),
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
], name="augmentation")

def augment(images, labels):
    images = augmentation(images, training=True)
    return images, labels

# Build final pipelines
train_ds = (train_ds
    .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .prefetch(tf.data.AUTOTUNE))

val_ds = (val_ds
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .prefetch(tf.data.AUTOTUNE))

# Verify
for imgs, lbls in train_ds.take(1):
    print(f"✅ Batch: {imgs.shape}, range=[{imgs.numpy().min():.1f}, {imgs.numpy().max():.1f}], labels={lbls.shape}")

# %% — Cell 6: Class Weights
print("\n" + "="*60)
print("STEP 3: Computing Class Weights")
print("="*60)

# Re-load dataset just for label counting (no transforms)
temp_ds = tf.keras.utils.image_dataset_from_directory(
    str(DATA_ROOT), validation_split=VALIDATION_SPLIT, subset="training",
    seed=RANDOM_SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int"
)
all_labels = np.concatenate([y.numpy() for _, y in temp_ds])
del temp_ds

weights = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=all_labels)
class_weights = {int(i): float(w) for i, w in enumerate(weights)}
print(f"Total training samples: {len(all_labels)}")
print(f"Weight range: [{min(weights):.3f}, {max(weights):.3f}]")

# %% — Cell 7: Build Model
print("\n" + "="*60)
print("STEP 4: Building EfficientNetB3")
print("="*60)

backbone = EfficientNetB3(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
backbone.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = backbone(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(512, activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs, name="EfficientNetB3_PlantDisease")

trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
print(f"✅ Total params: {model.count_params():,}, Trainable (head): {trainable:,}")

# %% — Cell 8: Phase 1 — Train Head
print("\n" + "="*60)
print("PHASE 1: Training Head (backbone frozen)")
print("="*60)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy", TopKCategoricalAccuracy(k=3, name="top3_accuracy")],
)

t0 = time.time()
history1 = model.fit(
    train_ds, validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    class_weight=class_weights,
    callbacks=[
        EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(OUTPUT_DIR / "best_phase1.h5"), monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-6, verbose=1),
        CSVLogger(str(OUTPUT_DIR / "phase1_log.csv")),
    ],
    verbose=1,
)
print(f"\n✅ Phase 1: {(time.time()-t0)/60:.1f} min, best val_acc: {max(history1.history['val_accuracy'])*100:.2f}%")

# %% — Cell 9: Phase 2 — Fine-tune
print("\n" + "="*60)
print("PHASE 2: Fine-tuning (last 30 layers)")
print("="*60)

backbone.trainable = True
for layer in backbone.layers[:-30]:
    layer.trainable = False

trainable = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
print(f"Trainable params: {trainable:,}")

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy", TopKCategoricalAccuracy(k=3, name="top3_accuracy")],
)

t0 = time.time()
history2 = model.fit(
    train_ds, validation_data=val_ds,
    epochs=PHASE2_EPOCHS,
    class_weight=class_weights,
    callbacks=[
        EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(OUTPUT_DIR / "best_phase2.h5"), monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=4, min_lr=1e-7, verbose=1),
        CSVLogger(str(OUTPUT_DIR / "phase2_log.csv")),
    ],
    verbose=1,
)
p2_best = max(history2.history['val_accuracy'])
print(f"\n✅ Phase 2: {(time.time()-t0)/60:.1f} min, best val_acc: {p2_best*100:.2f}%")

# %% — Cell 10: Save Model
print("\n" + "="*60)
print("SAVING MODEL")
print("="*60)

model.save(str(OUTPUT_DIR / "efficientnet_plant_disease.h5"))
size = (OUTPUT_DIR / "efficientnet_plant_disease.h5").stat().st_size / (1024*1024)
print(f"✅ Model saved ({size:.1f} MB)")

history = {
    "phase1": {k: [float(v) for v in vs] for k, vs in history1.history.items()},
    "phase2": {k: [float(v) for v in vs] for k, vs in history2.history.items()},
}
with open(OUTPUT_DIR / "training_history.json", "w") as f:
    json.dump(history, f, indent=2)

# %% — Cell 11: Training Curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("EfficientNetB3 Training", fontsize=14, fontweight="bold")

p1 = len(history1.history["accuracy"])
p2 = len(history2.history["accuracy"])
x1, x2 = range(1, p1+1), range(p1+1, p1+p2+1)

ax1.plot(x1, history1.history["accuracy"], "b-", label="P1 Train")
ax1.plot(x1, history1.history["val_accuracy"], "b--", label="P1 Val")
ax1.plot(x2, history2.history["accuracy"], "g-", label="P2 Train")
ax1.plot(x2, history2.history["val_accuracy"], "g--", label="P2 Val")
ax1.axvline(x=p1, color="r", ls=":", alpha=0.5)
ax1.set_title("Accuracy"); ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(x1, history1.history["loss"], "b-", label="P1 Train")
ax2.plot(x1, history1.history["val_loss"], "b--", label="P1 Val")
ax2.plot(x2, history2.history["loss"], "g-", label="P2 Train")
ax2.plot(x2, history2.history["val_loss"], "g--", label="P2 Val")
ax2.axvline(x=p1, color="r", ls=":", alpha=0.5)
ax2.set_title("Loss"); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(str(OUTPUT_DIR / "training_curves.png"), dpi=120)
plt.show()

# %% — Cell 12: Final Evaluation
val_loss, val_acc, val_top3 = model.evaluate(val_ds, verbose=1)
print(f"\n{'='*50}")
print(f"  FINAL RESULTS")
print(f"{'='*50}")
print(f"  Val Accuracy: {val_acc*100:.2f}%")
print(f"  Val Top-3:    {val_top3*100:.2f}%")
print(f"  Val Loss:     {val_loss:.4f}")
print(f"  Classes:      {NUM_CLASSES}")
print(f"{'='*50}")

# %% — Cell 13: Verify Outputs
print("\nOutput files:")
for f in ["efficientnet_plant_disease.h5", "class_indices.json"]:
    p = OUTPUT_DIR / f
    if p.exists():
        print(f"  ✅ {f} ({p.stat().st_size/1024/1024:.1f} MB)")
    else:
        print(f"  ❌ {f} MISSING")

print("""
🎉 DONE! Download these from the Output tab:
  • efficientnet_plant_disease.h5
  • class_indices.json
→ Place in plant-disease-detection/models/
""")
