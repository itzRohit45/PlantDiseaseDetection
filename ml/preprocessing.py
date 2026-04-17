"""
ml/preprocessing.py
===================
DIP Pipeline — 10-step Digital Image Processing pipeline from:
"Analysis of Diseased Leaf Images using Digital Image Processing
Techniques and SVM Classifier and Disease Severity Measurements
using Fuzzy Logic" (IJSER, Volume 11, Issue 8, August 2020)
Extended for EfficientNetB3 input (224x224).
"""

import base64
import io
import logging
import os
from typing import Dict, Any, Union

import cv2
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy
from scipy.stats import kurtosis, skew

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------

def encode_image_b64(rgb_array: np.ndarray) -> str:
    """
    Encode an RGB uint8 numpy array as a base64-encoded PNG string.
    Used by the backend predictor to send images over the REST API.

    Parameters
    ----------
    rgb_array : np.ndarray
        H x W x 3 uint8 array in RGB order.

    Returns
    -------
    str
        Base64-encoded PNG string (no data-URI prefix).
    """
    # Convert RGB → BGR for OpenCV encoding
    bgr = cv2.cvtColor(rgb_array.astype(np.uint8), cv2.COLOR_RGB2BGR)
    success, buf = cv2.imencode(".png", bgr)
    if not success:
        raise RuntimeError("cv2.imencode failed — cannot encode image to PNG")
    return base64.b64encode(buf).decode("utf-8")


# ---------------------------------------------------------------------------
# DIPPipeline class
# ---------------------------------------------------------------------------

class DIPPipeline:
    """
    Implements all 10 DIP steps from the IJSER 2020 paper, extended for
    EfficientNetB3 input (224x224 float32 [0,1]).

    Parameters
    ----------
    target_size : tuple[int, int]
        Final model input size. Default (224, 224).
    """

    def __init__(self, target_size: tuple = (224, 224)):
        self.target_size = target_size
        self.proc_size = (256, 256)  # intermediate processing size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, image_input: Union[str, np.ndarray, bytes, "base64"]) -> Dict[str, Any]:
        """
        Execute the full 10-step DIP pipeline on any supported input type.

        Parameters
        ----------
        image_input : str | np.ndarray | bytes
            • str       → file path or base64-encoded PNG/JPG string
            • np.ndarray → RGB (or RGBA) numpy array
            • bytes     → raw image bytes (JPEG/PNG binary)

        Returns
        -------
        dict with keys:
            original, resized, denoised, hsv, lab, enhanced, leaf_masked,
            leaf_mask, disease_segmented, disease_mask, glcm_features,
            percent_infection, model_input, pipeline_figure
        """
        results: Dict[str, Any] = {}

        # ── Step 1: Image Acquisition ──────────────────────────────────
        original = self._step1_load(image_input)
        results["original"] = original

        # ── Step 2: Resizing ──────────────────────────────────────────
        resized = self._step2_resize(original)
        results["resized"] = resized

        # ── Step 3: Noise Removal ─────────────────────────────────────
        denoised = self._step3_denoise(resized)
        results["denoised"] = denoised

        # ── Step 4: Color Space Conversions ───────────────────────────
        hsv, lab = self._step4_colorspaces(denoised)
        results["hsv"] = hsv
        results["lab"] = lab

        # ── Step 5: CLAHE Enhancement ─────────────────────────────────
        enhanced = self._step5_clahe(denoised, lab)
        results["enhanced"] = enhanced

        # ── Step 6: Background Removal / Leaf Segmentation ────────────
        leaf_masked, leaf_mask = self._step6_segment_leaf(enhanced, hsv)
        results["leaf_masked"] = leaf_masked
        results["leaf_mask"] = leaf_mask

        # ── Step 7: Disease Spot Segmentation via K-Means ─────────────
        disease_segmented, disease_mask = self._step7_kmeans_disease(
            leaf_masked, leaf_mask
        )
        results["disease_segmented"] = disease_segmented
        results["disease_mask"] = disease_mask

        # ── Step 8: GLCM Feature Extraction ───────────────────────────
        glcm_features = self._step8_glcm(leaf_masked)
        results["glcm_features"] = glcm_features

        # ── Step 9: Disease Severity Calculation ──────────────────────
        percent_infection = self._step9_severity(leaf_mask, disease_mask)
        results["percent_infection"] = percent_infection

        # ── Step 10: Prepare Final Model Input ────────────────────────
        model_input = self._step10_model_input(enhanced)
        results["model_input"] = model_input

        # ── Pipeline Visualization ────────────────────────────────────
        pipeline_figure = self._visualize(results)
        results["pipeline_figure"] = pipeline_figure

        return results

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    def _step1_load(self, image_input) -> np.ndarray:
        """
        STEP 1 — Image Acquisition and Loading
        Standardize all input types to a single uint8 RGB numpy array.
        """
        if isinstance(image_input, np.ndarray):
            img = image_input.copy()
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
            return img.astype(np.uint8)

        if isinstance(image_input, bytes):
            arr = np.frombuffer(image_input, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Could not decode raw bytes as an image")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if isinstance(image_input, str):
            # Check if it looks like a file path
            if os.path.exists(image_input):
                bgr = cv2.imread(image_input)
                if bgr is None:
                    raise ValueError(f"Could not read image file: {image_input}")
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Otherwise treat as base64
            try:
                # Strip data-URI header if present
                if "," in image_input:
                    image_input = image_input.split(",", 1)[1]
                raw = base64.b64decode(image_input)
                arr = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("cv2.imdecode returned None for base64 input")
                return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            except Exception as exc:
                raise ValueError(f"Could not decode base64 string: {exc}") from exc

        raise TypeError(
            f"Unsupported image_input type: {type(image_input)}. "
            "Expected str (path/base64), np.ndarray, or bytes."
        )

    def _step2_resize(self, img: np.ndarray) -> np.ndarray:
        """
        STEP 2 — Resizing
        Resize to 256x256 intermediate using LANCZOS4 with aspect-ratio
        preserved via reflection padding.
        """
        h, w = img.shape[:2]
        target_h, target_w = self.proc_size

        # Compute scale factor preserving aspect ratio
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # Pad to exactly proc_size with reflection padding
        pad_top = (target_h - new_h) // 2
        pad_bottom = target_h - new_h - pad_top
        pad_left = (target_w - new_w) // 2
        pad_right = target_w - new_w - pad_left

        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_REFLECT_101
        )
        return padded.astype(np.uint8)

    def _step3_denoise(self, img: np.ndarray) -> np.ndarray:
        """
        STEP 3 — Noise Removal
        Median filter (kernel=3) removes salt-and-pepper noise and JPEG
        artifacts non-linearly, preserving sharp leaf edges better than
        any linear (Gaussian) filter.
        """
        return cv2.medianBlur(img, 3)

    def _step4_colorspaces(self, img: np.ndarray):
        """
        STEP 4 — Color Space Conversions
        Returns (hsv, lab) both as uint8 arrays in their respective spaces.
        HSV → used for green-based leaf masking (Step 6).
        L*a*b* → used for CLAHE (Step 5) and disease K-Means (Step 7).
        """
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        return hsv, lab

    def _step5_clahe(self, img: np.ndarray, lab: np.ndarray) -> np.ndarray:
        """
        STEP 5 — Image Enhancement using CLAHE
        Apply CLAHE only on the L (luminance) channel of L*a*b* (clip=2.0,
        tileGrid=8x8) to normalise uneven illumination without colour shift.
        Merge back with original a* and b* channels and convert to RGB.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enhanced = clahe.apply(l_ch)
        merged_lab = cv2.merge([l_enhanced, a_ch, b_ch])
        enhanced_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)
        return enhanced_rgb.astype(np.uint8)

    def _step6_segment_leaf(
        self, enhanced: np.ndarray, hsv: np.ndarray
    ):
        """
        STEP 6 — Background Removal and Leaf Segmentation
        Multi-range HSV masking → morphological open/close → largest contour.
        Captures green (healthy) + yellow/brown/red (diseased) leaf tissue.
        Returns (leaf_masked_rgb, binary_leaf_mask).
        """
        # GREEN — healthy leaf tissue
        mask_green = cv2.inRange(
            hsv, np.array([20, 30, 30]), np.array([90, 255, 255])
        )
        # YELLOW/BROWN — chlorotic / necrotic tissue
        mask_yellow = cv2.inRange(
            hsv, np.array([10, 30, 50]), np.array([25, 255, 255])
        )
        # RED/DARK BROWN — severely diseased spots
        mask_red_low = cv2.inRange(
            hsv, np.array([0, 30, 40]), np.array([10, 255, 255])
        )
        mask_red_high = cv2.inRange(
            hsv, np.array([160, 30, 40]), np.array([180, 255, 255])
        )
        # DARK/BROWN — necrotic tissue with low saturation
        mask_dark = cv2.inRange(
            hsv, np.array([0, 10, 30]), np.array([30, 80, 180])
        )

        # Combine all masks
        mask = mask_green | mask_yellow | mask_red_low | mask_red_high | mask_dark

        # Morphological opening: remove small noise blobs
        kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_ellipse, iterations=2)
        # Morphological closing: fill holes in leaf interior
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=3)

        # Keep only the largest contour
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        clean_mask = np.zeros_like(mask)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            cv2.drawContours(clean_mask, [largest], -1, 255, cv2.FILLED)

        # If the mask is nearly empty (non-leaf background image), fall back
        if cv2.countNonZero(clean_mask) < 500:
            clean_mask = np.ones_like(mask) * 255

        # Apply mask to enhanced image
        leaf_masked = cv2.bitwise_and(enhanced, enhanced, mask=clean_mask)
        return leaf_masked.astype(np.uint8), clean_mask

    def _step7_kmeans_disease(
        self, leaf_masked: np.ndarray, leaf_mask: np.ndarray
    ):
        """
        STEP 7 — Disease Spot Segmentation using K-Means Clustering
        K=5 clusters on L*a*b* a+b channels of the leaf region.
        Disease clusters = all clusters with 'a' center above the healthy
        green baseline (i.e., shifted toward red/brown).
        Returns (colorized_segmentation_rgb, binary_disease_mask).
        """
        lab = cv2.cvtColor(leaf_masked, cv2.COLOR_RGB2LAB)
        a_channel = lab[:, :, 1]  # Green-Red opposition
        b_channel = lab[:, :, 2]  # Blue-Yellow opposition

        # Extract only leaf pixels
        leaf_pixels_mask = leaf_mask > 0
        leaf_a_values = a_channel[leaf_pixels_mask].astype(np.float32)
        leaf_b_values = b_channel[leaf_pixels_mask].astype(np.float32)

        if leaf_a_values.size < 5:
            disease_mask = np.zeros(leaf_mask.shape, dtype=np.uint8)
            colorized = leaf_masked.copy()
            return colorized.astype(np.uint8), disease_mask

        # K-Means on 2D (a, b) channels for better clustering
        k = 5
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        pixel_data = np.column_stack([leaf_a_values, leaf_b_values])
        _, labels, centers = cv2.kmeans(
            pixel_data, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS
        )
        labels = labels.flatten()
        a_centers = centers[:, 0]  # 'a' channel centers

        # In L*a*b*: a=128 is neutral, >128 is red/brown, <128 is green
        # Healthy green tissue has low 'a'; diseased has high 'a'
        # Mark clusters with 'a' center above the overall median as disease
        median_a = float(np.median(leaf_a_values))
        # Use a threshold: clusters significantly above median are diseased
        threshold_a = median_a + 5  # 5 units above median in 'a' channel
        disease_cluster_idxs = [i for i, c in enumerate(a_centers) if c > threshold_a]

        # Fallback: if nothing above threshold, pick the highest 'a' cluster
        if not disease_cluster_idxs:
            disease_cluster_idxs = [int(np.argmax(a_centers))]

        # Build full-resolution label map
        full_labels = np.full(leaf_mask.shape, -1, dtype=np.int32)
        full_labels[leaf_pixels_mask] = labels

        # Create binary disease mask (union of all disease clusters)
        disease_mask = np.zeros(leaf_mask.shape, dtype=np.uint8)
        for idx in disease_cluster_idxs:
            disease_mask[full_labels == idx] = 255

        # Colorize each cluster for visualization
        cluster_colors = [
            (34, 197, 94),    # green-1
            (74, 222, 128),   # green-2
            (234, 179, 8),    # yellow
            (249, 115, 22),   # orange
            (239, 68, 68),    # red — disease
        ]
        colorized = np.zeros((*leaf_mask.shape, 3), dtype=np.uint8)
        for i in range(k):
            color = (239, 68, 68) if i in disease_cluster_idxs else cluster_colors[min(i, len(cluster_colors)-1)]
            colorized[full_labels == i] = color

        return colorized.astype(np.uint8), disease_mask

    def _step8_glcm(self, leaf_masked: np.ndarray) -> Dict[str, float]:
        """
        STEP 8 — GLCM Feature Extraction (13 features, IJSER 2020 §3.4)
        Distances [1,2], angles [0°, 45°, 90°, 135°], 64 gray levels.
        Features: Contrast, Energy, Homogeneity, Correlation, Entropy,
        Mean, Std Dev, RMS, Variance, Smoothness, Kurtosis, Skewness, IDM.
        """
        gray = cv2.cvtColor(leaf_masked, cv2.COLOR_RGB2GRAY)

        # Reduce gray levels to 64 for computational efficiency
        gray_quantized = (gray // 4).astype(np.uint8)  # 256 → 64 levels

        distances = [1, 2]
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

        glcm = graycomatrix(
            gray_quantized,
            distances=distances,
            angles=angles,
            levels=64,
            symmetric=True,
            normed=True,
        )

        # Standard skimage haralick features
        contrast = float(np.mean(graycoprops(glcm, "contrast")))
        energy = float(np.mean(graycoprops(glcm, "energy")))
        homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
        correlation = float(np.mean(graycoprops(glcm, "correlation")))

        # Entropy — computed on the averaged GLCM
        glcm_avg = glcm.mean(axis=(2, 3))
        glcm_norm = glcm_avg / (glcm_avg.sum() + 1e-10)
        entropy = float(-(glcm_norm * np.log2(glcm_norm + 1e-10)).sum())

        # Pixel intensity statistics from gray image
        gray_f = gray.astype(np.float64)
        mean_val = float(np.mean(gray_f))
        std_val = float(np.std(gray_f))
        rms_val = float(np.sqrt(np.mean(gray_f ** 2)))
        variance = float(np.var(gray_f))
        smoothness = float(1 - 1 / (1 + variance)) if variance > 0 else 0.0
        kurt_val = float(kurtosis(gray_f.ravel()))
        skew_val = float(skew(gray_f.ravel()))

        # Inverse Difference Moment (IDM)
        i_idx, j_idx = np.mgrid[0:64, 0:64]
        idm = float(np.sum(glcm_norm / (1 + (i_idx - j_idx) ** 2)))

        return {
            "Contrast": contrast,
            "Energy": energy,
            "Homogeneity": homogeneity,
            "Correlation": correlation,
            "Entropy": entropy,
            "Mean": mean_val,
            "StdDev": std_val,
            "RMS": rms_val,
            "Variance": variance,
            "Smoothness": smoothness,
            "Kurtosis": kurt_val,
            "Skewness": skew_val,
            "IDM": idm,
        }

    def _step9_severity(
        self, leaf_mask: np.ndarray, disease_mask: np.ndarray
    ) -> float:
        """
        STEP 9 — Disease Severity Calculation
        PI = (AD / AT) * 100  where AT = total leaf pixels, AD = disease pixels.
        """
        at = int(np.count_nonzero(leaf_mask))
        ad = int(np.count_nonzero(disease_mask))
        if at == 0:
            return 0.0
        pi = (ad / at) * 100.0
        return float(np.clip(pi, 0.0, 100.0))

    def _step10_model_input(self, enhanced: np.ndarray) -> np.ndarray:
        """
        STEP 10 — Prepare Final Model Input
        Resize enhanced image (not masked) to 224x224 via LANCZOS4,
        convert to float32 in [0, 1].
        """
        h, w = self.target_size
        resized = cv2.resize(enhanced, (w, h), interpolation=cv2.INTER_LANCZOS4)
        model_input = resized.astype(np.float32) / 255.0
        return model_input

    # ------------------------------------------------------------------
    # Pipeline visualization
    # ------------------------------------------------------------------

    def _visualize(self, results: Dict[str, Any]) -> str:
        """
        Create a 3x4 matplotlib grid showing all pipeline stages.
        Returns a base64-encoded PNG string and saves pipeline_output.png.
        """
        pi = results.get("percent_infection", 0.0)

        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle(
            f"DIP Pipeline — Percent Infection: {pi:.1f}%",
            fontsize=16, fontweight="bold", y=1.01
        )
        fig.patch.set_facecolor("#0f172a")

        def _show(ax, img, title, cmap=None):
            ax.set_title(title, fontsize=9, color="white", pad=4)
            ax.axis("off")
            ax.set_facecolor("#1e293b")
            if cmap:
                ax.imshow(img, cmap=cmap)
            else:
                ax.imshow(img)

        axes_flat = axes.ravel()

        # 0 — Original
        _show(axes_flat[0], results["original"], "Step 1: Original")

        # 1 — Resized
        _show(axes_flat[1], results["resized"], "Step 2: Resized (256×256)")

        # 2 — Denoised
        _show(axes_flat[2], results["denoised"], "Step 3: Denoised (Median)")

        # 3 — HSV
        hsv_disp = cv2.cvtColor(results["hsv"], cv2.COLOR_HSV2RGB)
        _show(axes_flat[3], hsv_disp, "Step 4a: HSV Color Space")

        # 4 — L*a*b* (a channel)
        lab_a = results["lab"][:, :, 1]
        _show(axes_flat[4], lab_a, "Step 4b: L*a*b* (a-channel)", cmap="RdYlGn_r")

        # 5 — Enhanced
        _show(axes_flat[5], results["enhanced"], "Step 5: CLAHE Enhanced")

        # 6 — Leaf Masked
        _show(axes_flat[6], results["leaf_masked"], "Step 6: Leaf Segmented")

        # 7 — Disease Segmented
        _show(axes_flat[7], results["disease_segmented"], "Step 7: K-Means Clusters")

        # 8 — Disease Mask
        _show(axes_flat[8], results["disease_mask"], "Step 7b: Disease Mask", cmap="Reds")

        # 9 — GLCM bar chart
        glcm = results.get("glcm_features", {})
        if glcm:
            names = list(glcm.keys())
            vals = [glcm[n] for n in names]
            axes_flat[9].barh(names, vals, color="#22c55e")
            axes_flat[9].set_title("Step 8: GLCM Features", fontsize=9, color="white")
            axes_flat[9].tick_params(colors="white", labelsize=7)
            axes_flat[9].set_facecolor("#1e293b")
            for spine in axes_flat[9].spines.values():
                spine.set_edgecolor("#334155")
        else:
            axes_flat[9].axis("off")
            axes_flat[9].set_title("Step 8: GLCM Features", fontsize=9, color="white")
            axes_flat[9].set_facecolor("#1e293b")

        # 10 — Severity bar
        axes_flat[10].set_facecolor("#1e293b")
        axes_flat[10].set_title(f"Step 9: Severity — {pi:.1f}%", fontsize=9, color="white")
        color = "#22c55e" if pi < 20 else "#f59e0b" if pi < 60 else "#ef4444"
        axes_flat[10].barh(["Infection"], [pi], color=color)
        axes_flat[10].set_xlim(0, 100)
        axes_flat[10].tick_params(colors="white")
        for spine in axes_flat[10].spines.values():
            spine.set_edgecolor("#334155")

        # 11 — Model Input
        _show(axes_flat[11], results["model_input"], "Step 10: Model Input (224×224)")

        plt.tight_layout()

        # Save to disk
        try:
            fig.savefig("pipeline_output.png", dpi=100, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
        except Exception as exc:
            logger.warning("Could not save pipeline_output.png: %s", exc)

        # Encode as base64 PNG
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("utf-8")
        return b64


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <image_path>")
        sys.exit(1)

    pipeline = DIPPipeline()
    res = pipeline.run(sys.argv[1])
    print(f"Percent Infection: {res['percent_infection']:.2f}%")
    print(f"GLCM Features: {list(res['glcm_features'].keys())}")
    print(f"Model input shape: {res['model_input'].shape}")
    print("Pipeline visualization saved to pipeline_output.png")
