"""
Model architecture construction for Ore Image Classification:
- MobileNetV3 (Small) backbone with pretrained ImageNet weights
- Modular integration of Attention Mechanisms: None (Baseline), SE, ECA, CBAM
- Transfer learning with 2-phase training strategy:
  Phase 1: Feature head training (backbone frozen)
  Phase 2: Fine-tuning top backbone layers
"""

from typing import Tuple, Optional
import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model

import config
from attention import get_attention_layer


def build_ore_classifier(
    attention_type: str = "se",
    num_classes: int = config.NUM_CLASSES,
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    dropout_rate: float = config.DROPOUT_RATE,
    l2_reg: float = config.L2_REG,
    weights: str = "imagenet",
    model_name: Optional[str] = None
) -> Model:
    """
    Constructs a MobileNetV3-based classifier with an optional attention mechanism.

    Args:
        attention_type: One of 'baseline', 'none', 'se', 'eca', 'cbam'
        num_classes: Number of ore classes (default 7)
        input_shape: Shape of input image tensor (224, 224, 3)
        dropout_rate: Dropout rate for regularization in the classification head
        l2_reg: L2 weight penalty for dense layers
        weights: Pretrained weights ('imagenet' or None)
        model_name: Optional custom model name

    Returns:
        Compiled tf.keras.Model
    """
    attention_type = (attention_type or "baseline").lower().strip()
    if model_name is None:
        model_name = f"MobileNetV3_{attention_type.upper()}"

    # Step 1: Base MobileNetV3Small feature extractor
    base_model = tf.keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
        include_preprocessing=True
    )
    # Freeze backbone initially for transfer learning Phase 1
    base_model.trainable = False

    # Feature map from backbone has shape (batch, 7, 7, 576)
    inputs = base_model.input
    feature_map = base_model.output

    # Step 2: Attention Module integration
    attention_layer = get_attention_layer(attention_type, l2_reg=l2_reg)
    if attention_layer is not None:
        refined_features = attention_layer(feature_map)
    else:
        refined_features = feature_map

    # Step 3: Classification Head
    x = layers.GlobalAveragePooling2D(name="head_gap")(refined_features)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg),
        name="head_dense"
    )(x)
    x = layers.Dropout(dropout_rate * 0.5, name="head_dropout_2")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="ore_predictions"
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name=model_name)
    return model


def prepare_for_finetuning(model: Model, unfreeze_layers: int = 35) -> Model:
    """
    Unfreezes the top `unfreeze_layers` layers of the backbone for fine-tuning.
    Keeps BatchNormalization layers in inference mode to avoid corrupting statistics
    on smaller fine-tuning batch sizes.
    """
    # Identify the base model layers (all layers except head and attention)
    model.trainable = True

    # Count backbone layers
    # Set trainable status
    total_layers = len(model.layers)
    freeze_until = max(0, total_layers - unfreeze_layers)

    for i, layer in enumerate(model.layers):
        if i < freeze_until:
            layer.trainable = False
        else:
            # Best practice for fine-tuning: keep BatchNorm frozen in small datasets
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

    trainable_count = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    print(f"[model] Prepared for fine-tuning: {trainable_count:,} trainable parameters.")
    return model


def get_model_summary_dict(model: Model) -> dict:
    """Returns a dictionary containing parameter counts and model complexity."""
    total_params = model.count_params()
    trainable_params = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    non_trainable_params = total_params - trainable_params
    return {
        "model_name": model.name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "layers_count": len(model.layers)
    }


if __name__ == "__main__":
    for attn in ["baseline", "se", "eca", "cbam"]:
        m = build_ore_classifier(attention_type=attn, weights=None)
        info = get_model_summary_dict(m)
        print(f"Model: {info['model_name']} | Total Params: {info['total_params']:,} | Trainable: {info['trainable_params']:,}")
