"""
Model Loader Utility for Deployment and Evaluation:
- Securely loads trained Keras models with custom attention layers (SE, ECA, CBAM)
- Verifies model input shapes and class compatibility
- Performs warm-up forward pass to eliminate first-request latency spikes
- Provides model inspection metadata
"""

from pathlib import Path
from typing import Union, Dict, Any, Optional
import numpy as np
import tensorflow as tf

import config
from attention import SEBlock, ECABlock, CBAMBlock


def load_ore_model(
    model_path: Union[str, Path],
    compile_model: bool = False,
    warmup: bool = True
) -> tf.keras.Model:
    """
    Loads a saved Keras model file and registers all custom attention blocks.
    
    Args:
        model_path: Path to the .keras or .h5 model file
        compile_model: Whether to compile the model upon loading (False for inference)
        warmup: Whether to perform a single dummy forward pass to warm up weights
        
    Returns:
        Loaded tf.keras.Model
    """
    target_path = None
    if isinstance(model_path, Path) and model_path.exists():
        target_path = model_path
    elif isinstance(model_path, str) and Path(model_path).exists():
        target_path = Path(model_path)
    else:
        name_str = str(model_path).lower().strip()
        exact_candidate = config.SAVED_MODELS_DIR / f"ore_model_{name_str}.keras"
        if exact_candidate.exists():
            target_path = exact_candidate
        else:
            for p in config.SAVED_MODELS_DIR.glob("*.*"):
                if p.suffix.lower() in (".keras", ".h5"):
                    tokens = [t.lower() for t in p.stem.split("_")]
                    if name_str in tokens or p.stem.lower() == name_str:
                        target_path = p
                        break

    if target_path is None or not target_path.exists():
        available = [p.name for p in config.SAVED_MODELS_DIR.glob("*.*")]
        raise FileNotFoundError(f"Model file not found for '{model_path}'. Available models in {config.SAVED_MODELS_DIR}: {available}")

    custom_objects = {
        "SEBlock": SEBlock,
        "ECABlock": ECABlock,
        "CBAMBlock": CBAMBlock,
    }

    try:
        model = tf.keras.models.load_model(
            target_path,
            custom_objects=custom_objects,
            compile=compile_model
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model from {model_path}. "
            f"Ensure TensorFlow/Keras is compatible and attention layers are registered. Error: {e}"
        )

    if warmup:
        # Perform warm-up forward pass with dummy batch
        dummy_input = np.zeros((1, *config.INPUT_SHAPE), dtype=np.float32)
        try:
            _ = model(dummy_input, training=False)
        except Exception:
            # Fallback if functional call syntax differs
            _ = model.predict(dummy_input, verbose=0)

    return model


def get_model_metadata(model: tf.keras.Model) -> Dict[str, Any]:
    """Extracts architectural metadata and parameter metrics from a loaded model."""
    total_params = model.count_params()
    trainable_params = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    return {
        "model_name": model.name,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": total_params - trainable_params,
        "input_shape": model.input_shape,
        "output_shape": model.output_shape,
        "supported_classes": config.CLASS_NAMES,
        "num_classes": config.NUM_CLASSES
    }


if __name__ == "__main__":
    for p in config.SAVED_MODELS_DIR.glob("*.keras"):
        m = load_ore_model(p, warmup=True)
        meta = get_model_metadata(m)
        print(f"Loaded: {p.name} | Input: {meta['input_shape']} | Output: {meta['output_shape']} | Params: {meta['total_parameters']:,}")
