"""
Attention mechanisms for MobileNetV3 Ore Classification:
1. Squeeze-and-Excitation (SE)
2. Efficient Channel Attention (ECA)
3. Convolutional Block Attention Module (CBAM)

All modules are implemented as reusable Keras layers with complete
serialization support (get_config, from_config).
"""

import math
import tensorflow as tf
from tensorflow.keras import layers, regularizers


@tf.keras.utils.register_keras_serializable(package="OreAttention")
class SEBlock(layers.Layer):
    """
    Squeeze-and-Excitation (SE) Layer.
    Adaptively recalibrates channel-wise feature responses by explicitly
    modelling interdependencies between channels.
    """
    def __init__(self, reduction_ratio=16, l2_reg=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.l2_reg = l2_reg

    def build(self, input_shape):
        channels = input_shape[-1]
        reduced_channels = max(1, channels // self.reduction_ratio)
        self.gap = layers.GlobalAveragePooling2D(keepdims=True)
        self.fc1 = layers.Dense(
            reduced_channels,
            activation="relu",
            use_bias=False,
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name="se_fc1"
        )
        self.fc2 = layers.Dense(
            channels,
            activation="sigmoid",
            use_bias=False,
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name="se_fc2"
        )
        super().build(input_shape)

    def call(self, inputs):
        # inputs shape: (B, H, W, C)
        squeeze = self.gap(inputs)          # (B, 1, 1, C)
        excitation = self.fc1(squeeze)     # (B, 1, 1, C/r)
        excitation = self.fc2(excitation)  # (B, 1, 1, C)
        return layers.multiply([inputs, excitation])

    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction_ratio": self.reduction_ratio,
            "l2_reg": self.l2_reg
        })
        return config


@tf.keras.utils.register_keras_serializable(package="OreAttention")
class ECABlock(layers.Layer):
    """
    Efficient Channel Attention (ECA) Layer.
    Avoids dimensionality reduction and captures local cross-channel
    interaction via fast 1D convolution with adaptive kernel size k.
    """
    def __init__(self, gamma=2, b=1, l2_reg=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.b = b
        self.l2_reg = l2_reg

    def build(self, input_shape):
        channels = input_shape[-1]
        # Calculate adaptive kernel size k based on channel dimension C
        t = int(abs((math.log2(channels) + self.b) / self.gamma))
        k = t if t % 2 == 1 else t + 1
        self.k = max(3, k)  # minimum kernel size of 3

        self.gap = layers.GlobalAveragePooling2D()
        self.conv1d = layers.Conv1D(
            filters=1,
            kernel_size=self.k,
            padding="same",
            use_bias=False,
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name="eca_conv1d"
        )
        super().build(input_shape)

    def call(self, inputs):
        # inputs shape: (B, H, W, C)
        squeeze = self.gap(inputs)                   # (B, C)
        squeeze = tf.expand_dims(squeeze, axis=-1)   # (B, C, 1)
        weights = self.conv1d(squeeze)               # (B, C, 1)
        weights = tf.nn.sigmoid(weights)             # (B, C, 1)
        weights = tf.transpose(weights, perm=[0, 2, 1])  # (B, 1, C)
        weights = tf.expand_dims(weights, axis=1)    # (B, 1, 1, C)
        return inputs * weights

    def get_config(self):
        config = super().get_config()
        config.update({
            "gamma": self.gamma,
            "b": self.b,
            "l2_reg": self.l2_reg
        })
        return config


@tf.keras.utils.register_keras_serializable(package="OreAttention")
class CBAMBlock(layers.Layer):
    """
    Convolutional Block Attention Module (CBAM).
    Combines Channel Attention and Spatial Attention sequentially:
    Feature Map -> Channel Attention -> Spatial Attention -> Refined Map
    """
    def __init__(self, reduction_ratio=16, spatial_kernel_size=7, l2_reg=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.spatial_kernel_size = spatial_kernel_size
        self.l2_reg = l2_reg

    def build(self, input_shape):
        channels = input_shape[-1]
        reduced_channels = max(1, channels // self.reduction_ratio)

        # Shared MLP for Channel Attention
        self.mlp_shared1 = layers.Dense(
            reduced_channels,
            activation="relu",
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name="cbam_mlp1"
        )
        self.mlp_shared2 = layers.Dense(
            channels,
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name="cbam_mlp2"
        )

        # Spatial Attention Conv2D
        self.spatial_conv = layers.Conv2D(
            filters=1,
            kernel_size=self.spatial_kernel_size,
            padding="same",
            activation="sigmoid",
            use_bias=False,
            kernel_regularizer=regularizers.l2(self.l2_reg),
            name="cbam_spatial_conv"
        )
        super().build(input_shape)

    def _channel_attention(self, x):
        # Global Average Pooling
        avg_pool = tf.reduce_mean(x, axis=[1, 2], keepdims=False)  # (B, C)
        avg_out = self.mlp_shared2(self.mlp_shared1(avg_pool))

        # Global Max Pooling
        max_pool = tf.reduce_max(x, axis=[1, 2], keepdims=False)   # (B, C)
        max_out = self.mlp_shared2(self.mlp_shared1(max_pool))

        channel_scale = tf.nn.sigmoid(avg_out + max_out)           # (B, C)
        channel_scale = tf.reshape(channel_scale, [-1, 1, 1, x.shape[-1]])
        return x * channel_scale

    def _spatial_attention(self, x):
        # Channel-wise Average and Max Pooling
        avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)  # (B, H, W, 1)
        max_pool = tf.reduce_max(x, axis=-1, keepdims=True)   # (B, H, W, 1)
        concat = tf.concat([avg_pool, max_pool], axis=-1)     # (B, H, W, 2)
        spatial_scale = self.spatial_conv(concat)              # (B, H, W, 1)
        return x * spatial_scale

    def call(self, inputs):
        # Step 1: Channel Attention
        x_channel = self._channel_attention(inputs)
        # Step 2: Spatial Attention
        x_refined = self._spatial_attention(x_channel)
        return x_refined

    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction_ratio": self.reduction_ratio,
            "spatial_kernel_size": self.spatial_kernel_size,
            "l2_reg": self.l2_reg
        })
        return config


def get_attention_layer(attention_type: str, **kwargs):
    """
    Factory function returning the attention layer based on string identifier.
    Returns None if attention_type is 'baseline' or 'none'.
    """
    attention_type = (attention_type or "").lower().strip()
    if attention_type in ("none", "baseline", ""):
        return None
    elif attention_type == "se":
        return SEBlock(**kwargs)
    elif attention_type == "eca":
        return ECABlock(**kwargs)
    elif attention_type == "cbam":
        return CBAMBlock(**kwargs)
    else:
        raise ValueError(
            f"Unsupported attention type: '{attention_type}'. "
            f"Choose from: 'baseline', 'se', 'eca', 'cbam'."
        )
