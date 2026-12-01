"""
Grad-CAM (Gradient-Weighted Class Activation Mapping) Module for Ore Mineral Classification.
Visualizes discriminative regions (e.g. cleavage planes, crystalline bands) driving CNN predictions.
"""

import sys
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras


def get_target_conv_layer(model: keras.Model) -> str:
    """Identifies the last convolutional layer name for standard architectures."""
    model_name = model.name.lower()
    layer_names = {l.name for l in model.layers}

    if ("mobilenetv2" in model_name or "mobilenet_v2" in model_name) and "out_relu" in layer_names:
        return "out_relu"
    if "efficientnet" in model_name and "top_activation" in layer_names:
        return "top_activation"
    if "mobilenet" in model_name and "conv_pw_13_relu" in layer_names:
        return "conv_pw_13_relu"
    if "alexnet" in model_name and "alex_conv5" in layer_names:
        return "alex_conv5"

    # Generic fallback: search backwards for last 4D Conv2D or Activation feature map
    for layer in reversed(model.layers):
        if isinstance(layer, (keras.layers.Conv2D, keras.layers.DepthwiseConv2D, keras.layers.ReLU)):
            return layer.name
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Activation) and "output" not in layer.name:
            return layer.name
    raise ValueError(f"Could not automatically detect target conv layer in {model.name}")


def generate_gradcam(
    img_array: np.ndarray,
    model: keras.Model,
    target_layer_name: str = None,
    pred_index: int = None
) -> Tuple[np.ndarray, int]:
    """
    Computes Grad-CAM heatmap for an input image.
    Supports both Functional and Sequential Keras models cleanly.
    """
    if target_layer_name is None:
        target_layer_name = get_target_conv_layer(model)

    # Sequential models in Keras 3 require explicit forward pass through layers if model.inputs isn't bound
    if isinstance(model, keras.Sequential):
        target_layer = model.get_layer(target_layer_name)
        inp_tensor = tf.convert_to_tensor(img_array)
        with tf.GradientTape() as tape:
            x = inp_tensor
            conv_outputs = None
            for layer in model.layers:
                x = layer(x)
                if layer.name == target_layer.name:
                    conv_outputs = x
                    tape.watch(conv_outputs)
            predictions = x
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]
        grads = tape.gradient(class_channel, conv_outputs)
    else:
        grad_model = keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(target_layer_name).output, model.output]
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            if pred_index is None:
                pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]
        grads = tape.gradient(class_channel, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0.0)
    denom = tf.math.reduce_max(heatmap) + 1e-10
    heatmap = (heatmap / denom).numpy()

    return heatmap, int(pred_index)


def create_gradcam_overlay(
    raw_img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4
) -> np.ndarray:
    """
    Resizes heatmap and overlays with JET colormap onto original RGB image.
    raw_img: uint8 array of shape (H, W, 3) in range [0, 255].
    """
    h, w = raw_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = np.uint8(raw_img * (1.0 - alpha) + heatmap_color_rgb * alpha)
    return overlay
