"""
Explainable AI (XAI) using Gradient-weighted Class Activation Mapping (Grad-CAM):
- Computes visual explanations for predictions made by MobileNetV3 + Attention models.
- Auto-detects the deepest 4D feature map or accepts explicit layer targets.
- Overlays thermal heatmaps onto original ore specimen images.
"""

from typing import Tuple, Optional, Union
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from PIL import Image
import cv2


def find_target_conv_layer(model: Model) -> str:
    """
    Auto-detects the deepest convolutional or 4D feature map layer
    before the classification head.
    """
    # Look for attention layers first or 4D output layers before global pooling
    candidate = None
    for layer in reversed(model.layers):
        if layer.name == "head_gap":
            continue
        try:
            out_shape = layer.output.shape
            if len(out_shape) == 4 and out_shape[1] is not None and out_shape[1] > 1:
                return layer.name
        except Exception:
            continue

    # Fallback search by layer type
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.Multiply)):
            return layer.name

    return model.layers[-6].name


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: Model,
    last_conv_layer_name: Optional[str] = None,
    pred_index: Optional[int] = None
) -> np.ndarray:
    """
    Generates a Grad-CAM heatmap for a given input image array and model.

    Args:
        img_array: Preprocessed image batch array (shape: [1, 224, 224, 3])
        model: Trained Keras model
        last_conv_layer_name: Name of target layer (auto-detected if None)
        pred_index: Index of class to explain (top predicted class if None)

    Returns:
        2D numpy array heatmap with values in [0, 1]
    """
    if last_conv_layer_name is None:
        last_conv_layer_name = find_target_conv_layer(model)

    target_layer = model.get_layer(last_conv_layer_name)

    # Gradient Model: Maps model input to target layer output and final prediction
    grad_model = Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_score = predictions[:, pred_index]

    # Gradient of the class score with respect to target feature maps
    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        # Fallback if layer is non-differentiable directly
        return np.ones((img_array.shape[1], img_array.shape[2]), dtype=np.float32) * 0.5

    # Channel-wise mean pooling of gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weighted combination of feature maps
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # Apply ReLU to focus solely on features that positively contribute to class
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    return heatmap.numpy()


def overlay_gradcam(
    orig_img: Union[np.ndarray, Image.Image],
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Overlays a Grad-CAM heatmap on the original image.

    Args:
        orig_img: Original image as PIL Image or RGB numpy array
        heatmap: 2D numpy array in range [0, 1]
        alpha: Blending weight of heatmap (0.0 to 1.0)
        colormap: OpenCV colormap constant (default cv2.COLORMAP_JET)

    Returns:
        (superimposed_rgb, standalone_heatmap_rgb)
    """
    if isinstance(orig_img, Image.Image):
        img_np = np.array(orig_img.convert("RGB"))
    else:
        img_np = orig_img.copy()

    h, w = img_np.shape[:2]

    # Resize heatmap to match original image dimensions
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Convert to 8-bit unsigned integer (0-255)
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))

    # Apply color map (OpenCV produces BGR by default)
    heatmap_colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored_bgr, cv2.COLOR_BGR2RGB)

    # Blend original image and colored heatmap
    superimposed_rgb = cv2.addWeighted(
        img_np, 1.0 - alpha,
        heatmap_colored_rgb, alpha,
        0
    )

    return superimposed_rgb, heatmap_colored_rgb


if __name__ == "__main__":
    print("Testing gradcam module...")
    from model import build_ore_classifier
    test_model = build_ore_classifier("se", weights=None)
    dummy_input = np.random.uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
    hm = make_gradcam_heatmap(dummy_input, test_model)
    print("Grad-CAM heatmap shape:", hm.shape, "range:", hm.min(), "-", hm.max())
    overlay, _ = overlay_gradcam(np.zeros((224, 224, 3), dtype=np.uint8), hm)
    print("Superimposed image shape:", overlay.shape)
