"""
Inference and Prediction Pipeline:
- Loads trained models with custom attention layers
- Preprocesses uploaded images
- Generates 7-class probability distributions
- Implements Confidence-Based Uncertainty Detection
- Computes Grad-CAM heatmaps
- Enriches predictions with geological metadata
"""

import time
from pathlib import Path
from typing import Union, Dict, Any, Optional, Tuple
import numpy as np
from PIL import Image
import tensorflow as tf

import config
from attention import SEBlock, ECABlock, CBAMBlock
from gradcam import make_gradcam_heatmap, overlay_gradcam

# Cache loaded models in memory for fast interactive Streamlit queries
_LOADED_MODELS: Dict[str, tf.keras.Model] = {}


def get_available_model_files() -> Dict[str, Path]:
    """Finds all saved model files in SAVED_MODELS_DIR."""
    available = {}
    if not config.SAVED_MODELS_DIR.exists():
        return available

    for path in config.SAVED_MODELS_DIR.glob("*.*"):
        if path.suffix.lower() in (".keras", ".h5"):
            available[path.stem] = path
    return available


def load_trained_model(model_identifier: Union[str, Path]) -> tf.keras.Model:
    """
    Loads a saved model from disk or cache.
    Accepts attention type name (e.g. 'se', 'cbam') or a direct file path.
    """
    custom_objects = {
        "SEBlock": SEBlock,
        "ECABlock": ECABlock,
        "CBAMBlock": CBAMBlock,
    }

    if isinstance(model_identifier, str) and model_identifier in _LOADED_MODELS:
        return _LOADED_MODELS[model_identifier]

    # Resolve file path
    target_path = None
    if isinstance(model_identifier, Path) and model_identifier.exists():
        target_path = model_identifier
    else:
        model_str = str(model_identifier).lower().strip()
        # Check exact filename candidate first: ore_model_{model_str}.keras
        exact_candidate = config.SAVED_MODELS_DIR / f"ore_model_{model_str}.keras"
        if exact_candidate.exists():
            target_path = exact_candidate
        else:
            # Look in SAVED_MODELS_DIR with token match
            for candidate in config.SAVED_MODELS_DIR.glob("*.*"):
                if candidate.suffix.lower() in (".keras", ".h5"):
                    tokens = [t.lower() for t in candidate.stem.split("_")]
                    if model_str in tokens or candidate.stem.lower() == model_str:
                        target_path = candidate
                        break

    if target_path is None or not target_path.exists():
        raise FileNotFoundError(
            f"No trained model file found for identifier: '{model_identifier}'. "
            f"Available models in {config.SAVED_MODELS_DIR}: {[p.name for p in config.SAVED_MODELS_DIR.glob('*.*')]}"
        )

    print(f"[predict] Loading model from: {target_path}...")
    model = tf.keras.models.load_model(
        target_path,
        custom_objects=custom_objects,
        compile=False
    )
    _LOADED_MODELS[str(model_identifier)] = model
    return model


def preprocess_image(image_input: Union[str, Path, bytes, Image.Image, np.ndarray]) -> Tuple[np.ndarray, Image.Image]:
    """
    Converts various input formats to a standardized RGB batch array of shape (1, 224, 224, 3)
    and returns (batch_array, original_pil_image).
    Keeps values in [0, 255] float32 as expected by MobileNetV3's internal rescaling.
    """
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, bytes):
        import io
        pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        pil_img = Image.fromarray(image_input).convert("RGB")
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # Resize to model dimensions
    resized = pil_img.resize(config.IMG_SIZE, Image.Resampling.BILINEAR)
    img_array = np.array(resized, dtype=np.float32)
    batch_array = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)

    return batch_array, pil_img


def predict_ore(
    image_input: Union[str, Path, bytes, Image.Image, np.ndarray],
    model: tf.keras.Model,
    confidence_threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD,
    generate_gradcam: bool = True
) -> Dict[str, Any]:
    """
    Executes full ore inference pipeline:
    1. Preprocessing
    2. Forward pass & Softmax probabilities
    3. Confidence thresholding (Uncertainty Detection)
    4. Grad-CAM XAI explanation
    5. Geological profiling metadata
    """
    start_time = time.perf_counter()

    batch_array, pil_img = preprocess_image(image_input)

    # Model inference
    raw_preds = model.predict(batch_array, verbose=0)[0]
    inference_time_ms = (time.perf_counter() - start_time) * 1000.0

    # Probability analysis
    top_idx = int(np.argmax(raw_preds))
    top_confidence = float(raw_preds[top_idx])
    predicted_class = config.CLASS_NAMES[top_idx]

    # Confidence-based uncertainty detection (Stage 7)
    is_uncertain = top_confidence < confidence_threshold
    display_label = config.UNCERTAIN_LABEL if is_uncertain else predicted_class

    # Build full probability dictionary
    probabilities = {
        cls_name: float(raw_preds[i])
        for i, cls_name in enumerate(config.CLASS_NAMES)
    }

    # Ranked classes
    ranked = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)

    # Grad-CAM heatmap generation (Stage 8)
    superimposed_rgb = None
    standalone_heatmap_rgb = None
    if generate_gradcam:
        try:
            heatmap = make_gradcam_heatmap(batch_array, model, pred_index=top_idx)
            superimposed_rgb, standalone_heatmap_rgb = overlay_gradcam(pil_img, heatmap)
        except Exception as e:
            print(f"[predict] Grad-CAM generation warning: {e}")

    # Geological information for predicted class
    geological_info = config.ORE_METADATA.get(predicted_class, {})

    return {
        "predicted_class": predicted_class,
        "confidence": top_confidence,
        "confidence_percentage": round(top_confidence * 100, 2),
        "is_uncertain": is_uncertain,
        "display_label": display_label,
        "confidence_threshold": confidence_threshold,
        "probabilities": probabilities,
        "ranked_probabilities": ranked,
        "gradcam_overlay": superimposed_rgb,
        "gradcam_heatmap": standalone_heatmap_rgb,
        "geological_info": geological_info,
        "inference_time_ms": round(inference_time_ms, 2),
        "original_image": pil_img
    }
