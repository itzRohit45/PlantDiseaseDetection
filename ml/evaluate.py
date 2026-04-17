"""
ml/evaluate.py
==============
Model evaluation script for the Plant Disease Detection System.
Generates confusion matrix, training curves, per-class F1 chart,
and a comparison table vs. Custom CNN and SVM baselines.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline

from preprocessing import DIPPipeline

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect_images(test_dir: Path) -> Tuple[List[str], List[int], List[str]]:
    """Walk test_dir and return (paths, labels, class_names)."""
    class_names = sorted(d.name for d in test_dir.iterdir() if d.is_dir())
    class_to_idx = {n: i for i, n in enumerate(class_names)}
    paths, labels = [], []
    for class_name in class_names:
        for f in (test_dir / class_name).iterdir():
            if f.suffix.lower() in SUPPORTED_EXTENSIONS:
                paths.append(str(f))
                labels.append(class_to_idx[class_name])
    return paths, labels, class_names


def _run_dip_on_images(
    paths: List[str], labels: List[int]
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """
    Run DIPPipeline on each image.
    Returns (model_inputs, labels_array, glcm_feature_list).
    """
    pipeline = DIPPipeline()
    X_list, y_list, glcm_list = [], [], []
    for idx, (path, label) in enumerate(zip(paths, labels)):
        try:
            result = pipeline.run(path)
            X_list.append(result["model_input"])
            y_list.append(label)
            glcm_list.append(result["glcm_features"])
        except Exception as exc:
            logger.warning("Skipping %s: %s", path, exc)
        if (idx + 1) % 100 == 0:
            logger.info("Preprocessed %d / %d images", idx + 1, len(paths))
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32), glcm_list


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_model(
    model_path: str,
    test_dir: str,
    class_indices_path: str,
    history_path: str,
    output_dir: str,
) -> None:
    """
    Full evaluation pipeline.

    Parameters
    ----------
    model_path          : path to trained .h5 model
    test_dir            : path to PlantVillage test/ directory
    class_indices_path  : path to class_indices.json
    history_path        : path to training_history.json
    output_dir          : directory where plots are saved
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # ── Load model and class indices ──────────────────────────────────────
    logger.info("Loading model from %s …", model_path)
    model = tf.keras.models.load_model(model_path)

    with open(class_indices_path) as f:
        class_indices: Dict[str, str] = json.load(f)  # {"0": "Apple___Apple_scab", ...}
    class_names_ordered = [class_indices[str(i)] for i in range(len(class_indices))]

    # ── Collect images and preprocess ─────────────────────────────────────
    test_path = Path(test_dir)
    img_paths, true_labels, dir_class_names = _collect_images(test_path)
    logger.info("Found %d test images across %d classes", len(img_paths), len(dir_class_names))

    X_test, y_true, glcm_list = _run_dip_on_images(img_paths, true_labels)
    logger.info("Preprocessed %d images successfully", len(X_test))

    # ── Model predictions ─────────────────────────────────────────────────
    logger.info("Generating predictions …")
    batch_preds = model.predict(X_test, batch_size=32, verbose=1)
    y_pred = np.argmax(batch_preds, axis=1)

    # ── Metrics ───────────────────────────────────────────────────────────
    top1_acc = float(np.mean(y_pred == y_true)) * 100
    top3_acc = float(top_k_accuracy_score(y_true, batch_preds, k=3)) * 100
    macro_f1 = float(f1_score(y_true, y_pred, average="macro")) * 100

    print("\n" + "=" * 60)
    print(f"  Top-1 Accuracy : {top1_acc:.2f}%")
    print(f"  Top-3 Accuracy : {top3_acc:.2f}%")
    print(f"  Macro F1 Score : {macro_f1:.2f}%")
    print("=" * 60 + "\n")

    print(classification_report(y_true, y_pred, target_names=class_names_ordered))

    # ── PLOT 1: Confusion Matrix ──────────────────────────────────────────
    logger.info("Plotting confusion matrix …")
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig_cm, ax_cm = plt.subplots(figsize=(24, 20))
    sns.heatmap(
        cm * 100, annot=False, fmt=".1f", cmap="Blues",
        xticklabels=class_names_ordered,
        yticklabels=class_names_ordered,
        ax=ax_cm,
    )
    ax_cm.set_title(
        "EfficientNetB3 Confusion Matrix — PlantVillage 38 Classes",
        fontsize=14, pad=12,
    )
    ax_cm.set_xlabel("Predicted", fontsize=11)
    ax_cm.set_ylabel("True", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    fig_cm.tight_layout()
    cm_path = output_path / "confusion_matrix.png"
    fig_cm.savefig(str(cm_path), dpi=120, bbox_inches="tight")
    plt.close(fig_cm)
    logger.info("Saved → %s", cm_path)

    # ── PLOT 2: Training Curves ───────────────────────────────────────────
    logger.info("Plotting training curves …")
    with open(history_path) as f:
        history: Dict = json.load(f)

    p1 = history.get("phase1", {})
    p2 = history.get("phase2", {})

    p1_epochs = len(p1.get("accuracy", []))
    p2_epochs = len(p2.get("accuracy", []))
    x1 = np.arange(1, p1_epochs + 1)
    x2 = np.arange(p1_epochs + 1, p1_epochs + p2_epochs + 1)

    fig_tc, (ax_acc, ax_loss) = plt.subplots(2, 1, figsize=(12, 8))
    fig_tc.suptitle(
        "Training History — Phase 1 (Head) and Phase 2 (Fine-tune)",
        fontsize=13,
    )

    # Accuracy subplot
    ax_acc.plot(x1, p1.get("accuracy", []), "b-",  label="P1 Train Acc")
    ax_acc.plot(x1, p1.get("val_accuracy", []), "b--", label="P1 Val Acc")
    ax_acc.plot(x2, p2.get("accuracy", []), "g-",  label="P2 Train Acc")
    ax_acc.plot(x2, p2.get("val_accuracy", []), "g--", label="P2 Val Acc")
    ax_acc.axvline(x=p1_epochs, color="red", linestyle=":", label="Phase boundary")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend(fontsize=8)
    ax_acc.grid(True, alpha=0.3)

    # Loss subplot
    ax_loss.plot(x1, p1.get("loss", []), "b-",  label="P1 Train Loss")
    ax_loss.plot(x1, p1.get("val_loss", []), "b--", label="P1 Val Loss")
    ax_loss.plot(x2, p2.get("loss", []), "g-",  label="P2 Train Loss")
    ax_loss.plot(x2, p2.get("val_loss", []), "g--", label="P2 Val Loss")
    ax_loss.axvline(x=p1_epochs, color="red", linestyle=":", label="Phase boundary")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend(fontsize=8)
    ax_loss.grid(True, alpha=0.3)

    fig_tc.tight_layout()
    tc_path = output_path / "training_curves.png"
    fig_tc.savefig(str(tc_path), dpi=120, bbox_inches="tight")
    plt.close(fig_tc)
    logger.info("Saved → %s", tc_path)

    # ── PLOT 3: Per-Class F1 ──────────────────────────────────────────────
    logger.info("Plotting per-class F1 …")
    f1_per_class = f1_score(y_true, y_pred, average=None, labels=list(range(len(class_names_ordered))))
    sorted_idx = np.argsort(f1_per_class)
    sorted_names = [class_names_ordered[i] for i in sorted_idx]
    sorted_f1 = f1_per_class[sorted_idx]

    colors = [
        "#22c55e" if v >= 0.95 else "#f59e0b" if v >= 0.85 else "#ef4444"
        for v in sorted_f1
    ]

    fig_f1, ax_f1 = plt.subplots(figsize=(10, 14))
    ax_f1.barh(sorted_names, sorted_f1, color=colors, edgecolor="white", linewidth=0.4)
    ax_f1.set_xlim(0, 1.05)
    ax_f1.set_xlabel("F1 Score")
    ax_f1.set_title("Per-Class F1 Score — EfficientNetB3", fontsize=13)
    ax_f1.axvline(x=0.95, color="#22c55e", linestyle="--", alpha=0.6, label=">= 0.95")
    ax_f1.axvline(x=0.85, color="#f59e0b", linestyle="--", alpha=0.6, label=">= 0.85")
    ax_f1.legend(fontsize=8)
    ax_f1.tick_params(labelsize=8)
    fig_f1.tight_layout()
    f1_path = output_path / "per_class_f1.png"
    fig_f1.savefig(str(f1_path), dpi=120, bbox_inches="tight")
    plt.close(fig_f1)
    logger.info("Saved → %s", f1_path)

    # ── Comparison Table ──────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"  {'Model':<30}{'Top-1 Acc':>12}{'Top-3 Acc':>12}{'Macro F1':>12}{'Params':>14}")
    print("-" * 80)

    # Row 1 — EfficientNetB3 (current)
    params_eff = model.count_params()
    print(f"  {'EfficientNetB3 (ours)':<30}{top1_acc:>11.2f}%{top3_acc:>11.2f}%{macro_f1:>11.2f}%{params_eff:>14,}")

    # Row 2 — Custom CNN (load if exists)
    cnn_model_path = Path("../models/best_cnn.h5")
    if cnn_model_path.exists():
        cnn_model = tf.keras.models.load_model(str(cnn_model_path))
        cnn_preds = cnn_model.predict(X_test, batch_size=32, verbose=0)
        cnn_y_pred = np.argmax(cnn_preds, axis=1)
        cnn_top1 = float(np.mean(cnn_y_pred == y_true)) * 100
        cnn_top3 = float(top_k_accuracy_score(y_true, cnn_preds, k=3)) * 100
        cnn_f1 = float(f1_score(y_true, cnn_y_pred, average="macro")) * 100
        cnn_params = cnn_model.count_params()
        print(f"  {'Custom CNN':<30}{cnn_top1:>11.2f}%{cnn_top3:>11.2f}%{cnn_f1:>11.2f}%{cnn_params:>14,}")
    else:
        print(f"  {'Custom CNN':<30}{'N/A':>12}{'N/A':>12}{'N/A':>12}{'N/A':>14}")

    # Row 3 — SVM on GLCM features
    if glcm_list:
        logger.info("Training SVM on GLCM features for comparison …")
        feature_names = list(glcm_list[0].keys())
        X_glcm = np.array([[g[k] for k in feature_names] for g in glcm_list], dtype=np.float32)
        svm_clf = SkPipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True, max_iter=500)),
        ])
        svm_clf.fit(X_glcm, y_true)
        svm_pred = svm_clf.predict(X_glcm)
        svm_top1 = float(np.mean(svm_pred == y_true)) * 100
        svm_f1 = float(f1_score(y_true, svm_pred, average="macro")) * 100
        print(f"  {'SVM + GLCM (paper baseline)':<30}{svm_top1:>11.2f}%{'N/A':>12}{svm_f1:>11.2f}%{'~few K':>14}")
    else:
        print(f"  {'SVM + GLCM (paper baseline)':<30}{'N/A':>12}{'N/A':>12}{'N/A':>12}{'~few K':>14}")

    print("=" * 80 + "\n")
    logger.info("Evaluation complete. Plots saved to %s", output_dir)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    evaluate_model(
        model_path=os.getenv("MODEL_PATH", "../models/efficientnet_plant_disease.h5"),
        test_dir=os.getenv("TEST_DIR", "../data/PlantVillage/test"),
        class_indices_path=os.getenv("CLASS_INDICES", "../models/class_indices.json"),
        history_path=os.getenv("HISTORY_PATH", "../models/training_history.json"),
        output_dir=os.getenv("OUTPUT_DIR", "../models/eval_plots"),
    )
