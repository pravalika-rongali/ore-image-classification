"""
Attention modules for Fine-Grained Ore and Mineral Classification.
Compatible with Keras 3.x and TensorFlow 2.x backend.
Includes:
1. CBAM (Convolutional Block Attention Module - Channel & Spatial)
2. ECA (Efficient Channel Attention)
"""

import keras
import keras.ops as ops
import tensorflow as tf
from tensorflow.keras import layers


@keras.saving.register_keras_serializable(package="OreAttention")
class CBAMBlock(layers.Layer):
    """Serializable CBAM Layer matching trained checkpoint architecture."""

    def __init__(self, reduction_ratio=16, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.kernel_size = kernel_size

    def build(self, input_shape):
        channels = input_shape[-1]
        reduced = max(1, channels // self.reduction_ratio)
        self.mlp_1 = layers.Dense(reduced, activation="relu", use_bias=False)
        self.mlp_2 = layers.Dense(channels, use_bias=False)
        self.spatial_conv = layers.Conv2D(
            1, kernel_size=self.kernel_size, padding="same", activation="sigmoid", use_bias=False
        )
        super().build(input_shape)

    def call(self, inputs):
        avg_pool = tf.reduce_mean(inputs, axis=[1, 2], keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=[1, 2], keepdims=True)
        ch_att = tf.sigmoid(self.mlp_2(self.mlp_1(avg_pool)) + self.mlp_2(self.mlp_1(max_pool)))
        x = inputs * ch_att

        sp_avg = tf.reduce_mean(x, axis=-1, keepdims=True)
        sp_max = tf.reduce_max(x, axis=-1, keepdims=True)
        sp_concat = tf.concat([sp_avg, sp_max], axis=-1)
        sp_att = self.spatial_conv(sp_concat)
        return x * sp_att

    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction_ratio": self.reduction_ratio,
            "kernel_size": self.kernel_size
        })
        return config


def cbam_block(input_tensor, ratio=8, kernel_size=7, name="cbam"):
    """
    Convolutional Block Attention Module (CBAM).
    Sequentially infers attention maps along two separate dimensions:
    Channel and Spatial.
    """
    # ==========================
    # 1. CHANNEL ATTENTION MODULE
    # ==========================
    channel_axis = -1
    channels = input_tensor.shape[channel_axis]

    # Shared MLP
    dense_1 = layers.Dense(channels // ratio, activation="relu", use_bias=False, name=f"{name}_channel_dense1")
    dense_2 = layers.Dense(channels, use_bias=False, name=f"{name}_channel_dense2")

    # Global Average Pooling branch
    avg_pool = layers.GlobalAveragePooling2D(name=f"{name}_channel_avgpool")(input_tensor)
    avg_out = dense_2(dense_1(avg_pool))

    # Global Max Pooling branch
    max_pool = layers.GlobalMaxPooling2D(name=f"{name}_channel_maxpool")(input_tensor)
    max_out = dense_2(dense_1(max_pool))

    # Combine branches via Sigmoid
    channel_attention = layers.Activation("sigmoid", name=f"{name}_channel_sigmoid")(
        layers.Add(name=f"{name}_channel_add")([avg_out, max_out])
    )
    channel_refined = layers.Multiply(name=f"{name}_channel_multiply")([input_tensor, channel_attention])

    # ==========================
    # 2. SPATIAL ATTENTION MODULE
    # ==========================
    avg_pool_sp = ops.mean(channel_refined, axis=channel_axis, keepdims=True)
    max_pool_sp = ops.max(channel_refined, axis=channel_axis, keepdims=True)
    concat_sp = layers.Concatenate(axis=channel_axis, name=f"{name}_spatial_concat")([avg_pool_sp, max_pool_sp])

    spatial_attention = layers.Conv2D(
        filters=1,
        kernel_size=(kernel_size, kernel_size),
        padding="same",
        activation="sigmoid",
        use_bias=False,
        name=f"{name}_spatial_conv"
    )(concat_sp)

    refined_output = layers.Multiply(name=f"{name}_spatial_multiply")([channel_refined, spatial_attention])
    return refined_output


def eca_block(input_tensor, k_size=3, name="eca"):
    """
    Efficient Channel Attention (ECA) module.
    Avoids dimensionality reduction and uses fast 1D convolution across channels.
    """
    channels = input_tensor.shape[-1]
    x = layers.GlobalAveragePooling2D(name=f"{name}_avgpool")(input_tensor)
    x = layers.Reshape((channels, 1), name=f"{name}_reshape")(x)
    x = layers.Conv1D(1, kernel_size=k_size, padding="same", use_bias=False, name=f"{name}_conv1d")(x)
    x = layers.Activation("sigmoid", name=f"{name}_sigmoid")(x)
    x = layers.Reshape((1, 1, channels), name=f"{name}_expand")(x)
    return layers.Multiply(name=f"{name}_multiply")([input_tensor, x])
