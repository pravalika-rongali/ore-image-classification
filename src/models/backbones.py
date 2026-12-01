"""
Standardized model architecture builders for Ore Image Classification.
Constructs single-graph functional models to enable seamless Grad-CAM backward-pass gradients.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from src.models.attention import cbam_block, eca_block


def build_classification_head(x, num_classes: int, dropout_rate: float = 0.3) -> tf.Tensor:
    """Standardized projection head for mineral classification."""
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="head_batch_norm")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="head_dense_256"
    )(x)
    x = layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return outputs


def build_model(
    model_name: str,
    num_classes: int = 7,
    input_shape: Tuple[int, int, int] = (224, 224, 3)
) -> Tuple[keras.Model, Optional[keras.Model]]:
    """
    Constructs and returns (model, base_backbone).
    If model is trained from scratch (e.g. AlexNet), base_backbone is None.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    name_clean = model_name.strip()

    if name_clean == "MobileNetV2":
        base_model = tf.keras.applications.MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_tensor=inputs
        )
        outputs = build_classification_head(base_model.output, num_classes)
        model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2")
        return model, base_model

    elif name_clean == "EfficientNetB0":
        base_model = tf.keras.applications.EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_tensor=inputs
        )
        outputs = build_classification_head(base_model.output, num_classes)
        model = keras.Model(inputs=inputs, outputs=outputs, name="EfficientNetB0")
        return model, base_model

    elif name_clean == "EfficientNetB0_CBAM":
        base_model = tf.keras.applications.EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_tensor=inputs
        )
        attended_features = cbam_block(base_model.output, ratio=8, name="cbam_ore")
        outputs = build_classification_head(attended_features, num_classes)
        model = keras.Model(inputs=inputs, outputs=outputs, name="EfficientNetB0_CBAM")
        return model, base_model

    elif name_clean == "MobileNet":
        base_model = tf.keras.applications.MobileNet(
            weights="imagenet",
            include_top=False,
            input_tensor=inputs
        )
        outputs = build_classification_head(base_model.output, num_classes)
        model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNet")
        return model, base_model

    elif name_clean == "AlexNet":
        # Classic 5-Conv, 3-FC AlexNet architecture adapted for 224x224
        x = layers.Conv2D(96, (11, 11), strides=(4, 4), activation="relu", name="alex_conv1")(inputs)
        x = layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), name="alex_pool1")(x)
        x = layers.Conv2D(256, (5, 5), padding="same", activation="relu", name="alex_conv2")(x)
        x = layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), name="alex_pool2")(x)
        x = layers.Conv2D(384, (3, 3), padding="same", activation="relu", name="alex_conv3")(x)
        x = layers.Conv2D(384, (3, 3), padding="same", activation="relu", name="alex_conv4")(x)
        x = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="alex_conv5")(x)
        x = layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2), name="alex_pool5")(x)
        x = layers.Flatten(name="alex_flatten")(x)
        x = layers.Dense(1024, activation="relu", name="alex_fc1")(x)
        x = layers.Dropout(0.5, name="alex_drop1")(x)
        x = layers.Dense(512, activation="relu", name="alex_fc2")(x)
        x = layers.Dropout(0.5, name="alex_drop2")(x)
        outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
        model = keras.Model(inputs=inputs, outputs=outputs, name="AlexNet")
        return model, None

    else:
        raise ValueError(f"Unknown architecture requested: '{model_name}'.")


if __name__ == "__main__":
    for m in ["MobileNetV2", "EfficientNetB0", "EfficientNetB0_CBAM", "AlexNet"]:
        mdl, base = build_model(m, num_classes=7)
        print(f"Model '{m}': Total Params = {mdl.count_params():,}, Has Base = {base is not None}")
