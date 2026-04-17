"""
ml/gradcam.py
=============
Robust Explainable AI (XAI) for plant disease prediction.

Uses Input Saliency (Gradient of output w.r.t input pixels) to generate
a heat map. This approach is 100% compatible with complex ensemble models
(e.g., ResNet+DenseNet) and completely avoids the Keras graph disconnection
issues that happen in standard Grad-CAM with nested functional APIs.
"""

import logging
from typing import Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)

def generate_gradcam(
    model: tf.keras.Model,
    img_array: np.ndarray,
    class_idx: int,
    layer_name: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate an Input Saliency heatmap.
    Returns:
        original_img (uint8)
        heatmap_jet_rgb (uint8)
        superimposed_rgb (uint8)
    """
    img_batch = np.expand_dims(img_array, axis=0).astype(np.float32)
    
    try:
        # We wrap the image in a tf.Variable so GradientTape can watch it
        img_tensor = tf.Variable(img_batch)
        
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(img_tensor)
            predictions = model(img_tensor, training=False)
            class_score = predictions[:, class_idx]
            
        # Get gradient of the top class score w.r.t the input image pixels
        grads = tape.gradient(class_score, img_tensor)
        
        if grads is None:
            raise ValueError("Saliency gradients are None")
            
        # Take absolute value of gradients and multiply by input (Gradient*Input)
        attribution = tf.abs(grads * img_tensor)
        
        # Max across color channels to get a 2D map
        heatmap = tf.reduce_max(attribution, axis=-1)[0].numpy()
        
        # Smooth with a large Gaussian blur for visual appeal (like Grad-CAM)
        heatmap = cv2.GaussianBlur(heatmap, (25, 25), 10)
        
    except Exception as e:
        logger.warning(f"XAI failed: {e} — returning uniform heatmap")
        heatmap = np.ones((224, 224), dtype=np.float32) * 0.5
        
    # Process heatmap
    heatmap = np.maximum(heatmap, 0)
    max_val = heatmap.max()
    if max_val > 0:
        heatmap = heatmap / max_val
        
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    if heatmap_uint8.shape != (224, 224):
        heatmap_uint8 = cv2.resize(heatmap_uint8, (224, 224))
        
    # Apply JET colourmap
    heatmap_jet_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_jet_rgb = cv2.cvtColor(heatmap_jet_bgr, cv2.COLOR_BGR2RGB)
    original_uint8 = (img_array * 255).astype(np.uint8)
    
    # Overlay
    superimposed_bgr = cv2.addWeighted(
        cv2.cvtColor(original_uint8, cv2.COLOR_RGB2BGR), 0.6,
        heatmap_jet_bgr, 0.4, 0
    )
    superimposed_rgb = cv2.cvtColor(superimposed_bgr, cv2.COLOR_BGR2RGB)
    
    return original_uint8, heatmap_jet_rgb, superimposed_rgb
