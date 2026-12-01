"""
Comprehensive Experimental Comparison & Evaluation Engine:
Compares 4 CNN Architectures + CBAM Attention on the 70/15/15 Ore Dataset:
  1. EfficientNetB0 (Baseline Transfer Learning & Fine-Tuning)
  2. AlexNet-style CNN (Trained from Scratch)
  3. MobileNet (Depthwise Separable Transfer Learning)
  4. MobileNetV2 (Inverted Residual Transfer Learning)
  5. EfficientNetB0 + CBAM Attention Extension
Produces:
  - Genuine Test Accuracy, Precision, Recall, F1 (Macro & Weighted)
  - Confusion Matrices with true labels (shuffle=False)
  - Training & Validation Loss/Accuracy Curves
  - Grad-CAM Thermal Heatmap Visualizations
  - Computational Complexity (Parameters, Size MB, Inference Latency)
  - CSV Comparison Table and Publication-Ready Plots
"""

import os
import sys
import time
import json
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Set random seeds for reproducibility
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_split_70_15_15"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

RESULTS_DIR = BASE_DIR / "ore_classification_results"
MODELS_DIR = RESULTS_DIR / "saved_models"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = RESULTS_DIR / "reports"
GRADCAM_DIR = RESULTS_DIR / "gradcam"

for d in [RESULTS_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR, GRADCAM_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Image & Training Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_PHASE1 = 12
EPOCHS_PHASE2 = 12

CLASS_NAMES = sorted([d.name for d in TRAIN_DIR.iterdir() if d.is_dir()])
NUM_CLASSES = len(CLASS_NAMES)
print(f"[DATASET] Discovered {NUM_CLASSES} Mineral Classes: {CLASS_NAMES}")


# ---------------------------------------------------------------------------
# 1. Custom CBAM Layer Implementation (Phase 10)
# ---------------------------------------------------------------------------
@tf.keras.utils.register_keras_serializable(package="OreAttention")
class CBAMBlock(layers.Layer):
    """Convolutional Block Attention Module (Channel + Spatial Attention)."""
    def __init__(self, reduction_ratio=16, kernel_size=7, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.kernel_size = kernel_size

    def build(self, input_shape):
        channels = input_shape[-1]
        reduced = max(1, channels // self.reduction_ratio)
        self.mlp_1 = layers.Dense(reduced, activation="relu", use_bias=False)
        self.mlp_2 = layers.Dense(channels, use_bias=False)
        self.spatial_conv = layers.Conv2D(1, kernel_size=self.kernel_size, padding="same", activation="sigmoid", use_bias=False)
        super().build(input_shape)

    def call(self, inputs):
        # Channel Attention
        avg_pool = tf.reduce_mean(inputs, axis=[1, 2], keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=[1, 2], keepdims=True)
        ch_att = tf.sigmoid(self.mlp_2(self.mlp_1(avg_pool)) + self.mlp_2(self.mlp_1(max_pool)))
        x = inputs * ch_att

        # Spatial Attention
        sp_avg = tf.reduce_mean(x, axis=-1, keepdims=True)
        sp_max = tf.reduce_max(x, axis=-1, keepdims=True)
        sp_concat = tf.concat([sp_avg, sp_max], axis=-1)
        sp_att = self.spatial_conv(sp_concat)
        return x * sp_att


# ---------------------------------------------------------------------------
# 2. Data Generators with Model-Specific Preprocessing
# ---------------------------------------------------------------------------
def get_generators(model_name: str):
    """
    Returns train, val, and test generators with appropriate model preprocessing:
      - EfficientNetB0 / EfficientNet_CBAM: tf.keras.applications.efficientnet.preprocess_input
      - MobileNet: tf.keras.applications.mobilenet.preprocess_input
      - MobileNetV2: tf.keras.applications.mobilenet_v2.preprocess_input
      - AlexNet: rescale=1./255 (standard feature normalization)
    """
    if "efficientnet" in model_name.lower():
        preprocess_fn = tf.keras.applications.efficientnet.preprocess_input
        rescale = None
    elif "mobilenetv2" in model_name.lower():
        preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
        rescale = None
    elif "mobilenet" in model_name.lower():
        preprocess_fn = tf.keras.applications.mobilenet.preprocess_input
        rescale = None
    else:  # AlexNet
        preprocess_fn = None
        rescale = 1.0 / 255.0

    train_datagen = ImageDataGenerator(
        rescale=rescale,
        preprocessing_function=preprocess_fn,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.85, 1.15],
        fill_mode="nearest"
    )

    val_test_datagen = ImageDataGenerator(
        rescale=rescale,
        preprocessing_function=preprocess_fn
    )

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED
    )

    val_gen = val_test_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
        seed=SEED
    )

    # CRITICAL: shuffle=False for test generator to ensure deterministic metric alignment
    test_gen = val_test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
        seed=SEED
    )

    return train_gen, val_gen, test_gen


# ---------------------------------------------------------------------------
# 3. Model Architecture Builders
# ---------------------------------------------------------------------------
def build_alexnet(num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """AlexNet-style Architecture adapted for 224x224x3 input."""
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3), name="input_alexnet"),
        layers.Conv2D(64, kernel_size=11, strides=4, padding="valid", activation="relu"),
        layers.MaxPooling2D(pool_size=3, strides=2),
        layers.BatchNormalization(),

        layers.Conv2D(192, kernel_size=5, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=3, strides=2),
        layers.BatchNormalization(),

        layers.Conv2D(384, kernel_size=3, padding="same", activation="relu"),
        layers.Conv2D(256, kernel_size=3, padding="same", activation="relu"),
        layers.Conv2D(256, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=3, strides=2),

        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax", name="output_classification")
    ], name="AlexNet_Style")
    return model


def build_efficientnet(num_classes: int = NUM_CLASSES, with_cbam: bool = False) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """EfficientNetB0 with custom head and optional CBAM attention."""
    base_model = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    x = base_model.output
    if with_cbam:
        x = CBAMBlock(name="cbam_module")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn")(x)
    x = layers.Dropout(0.4, name="drop1")(x)
    x = layers.Dense(256, activation="relu", name="dense256")(x)
    x = layers.Dropout(0.3, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_classification")(x)

    model_name = "EfficientNetB0_CBAM" if with_cbam else "EfficientNetB0"
    model = tf.keras.Model(inputs=base_model.input, outputs=outputs, name=model_name)
    return model, base_model


def build_mobilenet(num_classes: int = NUM_CLASSES) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """MobileNet (V1) with custom head."""
    base_model = tf.keras.applications.MobileNet(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn")(x)
    x = layers.Dropout(0.4, name="drop1")(x)
    x = layers.Dense(256, activation="relu", name="dense256")(x)
    x = layers.Dropout(0.3, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_classification")(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=outputs, name="MobileNet_V1")
    return model, base_model


def build_mobilenetv2(num_classes: int = NUM_CLASSES) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """MobileNetV2 with custom head."""
    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="bn")(x)
    x = layers.Dropout(0.4, name="drop1")(x)
    x = layers.Dense(256, activation="relu", name="dense256")(x)
    x = layers.Dropout(0.3, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_classification")(x)

    model = tf.keras.Model(inputs=base_model.input, outputs=outputs, name="MobileNet_V2")
    return model, base_model


# ---------------------------------------------------------------------------
# 4. Training Engine with 2-Phase Strategy
# ---------------------------------------------------------------------------
def train_model(model_name: str) -> Tuple[tf.keras.Model, Dict[str, Any], float]:
    """Trains a model with stage 1 feature extraction and stage 2 fine tuning."""
    print(f"\n{'='*70}\n[TRAINING PIPELINE] Starting Training: {model_name}\n{'='*70}")
    train_gen, val_gen, test_gen = get_generators(model_name)

    start_train_time = time.perf_counter()
    history_combined = defaultdict(list)

    if model_name == "AlexNet":
        model = build_alexnet()
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-4),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        ckpt_path = MODELS_DIR / f"{model_name}_best.keras"
        cb_list = [
            callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_accuracy", save_best_only=True, verbose=0),
            callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=0),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=0)
        ]
        hist = model.fit(train_gen, validation_data=val_gen, epochs=20, callbacks=cb_list, verbose=1)
        for k, v in hist.history.items():
            history_combined[k].extend(v)

    else:
        # Transfer Learning Architectures
        if model_name == "EfficientNetB0":
            model, base = build_efficientnet(with_cbam=False)
            unfreeze_layers = 30
        elif model_name == "EfficientNetB0_CBAM":
            model, base = build_efficientnet(with_cbam=True)
            unfreeze_layers = 30
        elif model_name == "MobileNet":
            model, base = build_mobilenet()
            unfreeze_layers = 25
        elif model_name == "MobileNetV2":
            model, base = build_mobilenetv2()
            unfreeze_layers = 30
        else:
            raise ValueError(f"Unknown model: {model_name}")

        # Phase 1: Train Head Only
        print(f"  --> Phase 1: Training Classification Head ({EPOCHS_PHASE1} epochs max)...")
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        cb_phase1 = [
            callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=0)
        ]
        hist1 = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_PHASE1, callbacks=cb_phase1, verbose=1)
        for k, v in hist1.history.items():
            history_combined[k].extend(v)

        # Phase 2: Fine-Tuning Top Backbone Layers
        print(f"  --> Phase 2: Fine-Tuning Top {unfreeze_layers} Layers with lr=1e-5 ({EPOCHS_PHASE2} epochs max)...")
        base.trainable = True
        for layer in base.layers[:-unfreeze_layers]:
            layer.trainable = False

        # Keep BatchNorm in inference mode
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        ckpt_path = MODELS_DIR / f"{model_name}_best.keras"
        cb_phase2 = [
            callbacks.ModelCheckpoint(str(ckpt_path), monitor="val_accuracy", save_best_only=True, verbose=0),
            callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=0),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=0)
        ]
        hist2 = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS_PHASE2, callbacks=cb_phase2, verbose=1)
        for k, v in hist2.history.items():
            history_combined[k].extend(v)

    total_train_time = time.perf_counter() - start_train_time
    print(f"[TRAINING COMPLETE] {model_name} trained in {total_train_time:.1f} seconds.")

    # Save final model
    final_path = MODELS_DIR / f"{model_name}_final.keras"
    model.save(str(final_path))

    return model, dict(history_combined), total_train_time


# ---------------------------------------------------------------------------
# 5. Evaluation & Confusion Matrix Engine
# ---------------------------------------------------------------------------
def evaluate_model(model: tf.keras.Model, model_name: str, train_time: float, history: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluates model strictly on the untouched test generator."""
    print(f"\n[EVALUATION] Computing Test Set Metrics for: {model_name}")
    _, _, test_gen = get_generators(model_name)

    # Measure inference latency over test set
    t0 = time.perf_counter()
    y_prob = model.predict(test_gen, verbose=0)
    inference_ms = ((time.perf_counter() - t0) * 1000.0) / len(test_gen.classes)

    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_gen.classes

    acc = accuracy_score(y_true, y_pred)
    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    clf_rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)

    total_params = model.count_params()
    final_model_path = MODELS_DIR / f"{model_name}_final.keras"
    model_size_mb = final_model_path.stat().st_size / (1024 * 1024) if final_model_path.exists() else 0.0

    print(f"  --> Accuracy:        {acc*100:.2f}%")
    print(f"  --> Weighted F1:     {f1_weighted*100:.2f}%")
    print(f"  --> Macro F1:        {f1_macro*100:.2f}%")
    print(f"  --> Inference Speed: {inference_ms:.2f} ms/sample")
    print(f"  --> Total Params:    {total_params:,}")

    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        cbar=True, annot_kws={"size": 11, "weight": "bold"}
    )
    plt.title(f"Confusion Matrix — {model_name}\n(Test Accuracy: {acc*100:.2f}%, Weighted F1: {f1_weighted*100:.2f}%)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Predicted Class", fontsize=11, fontweight="bold")
    plt.ylabel("Actual True Class", fontsize=11, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_path = PLOTS_DIR / f"confusion_matrix_{model_name.lower()}.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # Plot Learning Curves
    epochs_range = range(1, len(history.get("accuracy", [])) + 1)
    if len(epochs_range) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(epochs_range, history["accuracy"], "b-o", label="Training Accuracy", markersize=4)
        axes[0].plot(epochs_range, history["val_accuracy"], "r-s", label="Validation Accuracy", markersize=4)
        axes[0].set_title(f"{model_name} — Accuracy vs Epochs", fontsize=11, fontweight="bold")
        axes[0].set_xlabel("Epochs")
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.5)

        axes[1].plot(epochs_range, history["loss"], "b-o", label="Training Loss", markersize=4)
        axes[1].plot(epochs_range, history["val_loss"], "r-s", label="Validation Loss", markersize=4)
        axes[1].set_title(f"{model_name} — Loss vs Epochs", fontsize=11, fontweight="bold")
        axes[1].set_xlabel("Epochs")
        axes[1].set_ylabel("Categorical Crossentropy Loss")
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.5)

        plt.suptitle(f"Training & Validation History: {model_name}", fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()
        curves_path = PLOTS_DIR / f"learning_curves_{model_name.lower()}.png"
        plt.savefig(curves_path, dpi=300)
        plt.close()

    return {
        "model_name": model_name,
        "test_accuracy": float(acc),
        "weighted_precision": float(prec_weighted),
        "weighted_recall": float(rec_weighted),
        "weighted_f1": float(f1_weighted),
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "macro_f1": float(f1_macro),
        "inference_ms": round(inference_ms, 2),
        "train_time_sec": round(train_time, 1),
        "total_parameters": total_params,
        "model_size_mb": round(model_size_mb, 2),
        "classification_report": clf_rep,
        "confusion_matrix": cm.tolist(),
        "history": history
    }


# ---------------------------------------------------------------------------
# 6. Grad-CAM Explainable AI Engine (Phase 9)
# ---------------------------------------------------------------------------
def run_gradcam(model: tf.keras.Model, model_name: str, num_samples: int = 4):
    """Generates Grad-CAM saliency heatmaps for correctly and misclassified test samples."""
    print(f"\n[GRAD-CAM] Generating Visual Explanations for {model_name}...")
    _, _, test_gen = get_generators(model_name)

    # Locate last convolutional layer
    last_conv_layer = None
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4 and ("conv" in layer.name.lower() or "activation" in layer.name.lower() or "block" in layer.name.lower()):
                last_conv_layer = layer
                break
        except Exception:
            continue

    if last_conv_layer is None:
        for layer in reversed(model.layers):
            try:
                if len(layer.output.shape) == 4:
                    last_conv_layer = layer
                    break
            except Exception:
                continue

    if last_conv_layer is None:
        print(f"  [Grad-CAM] Could not locate 4D conv layer for {model_name}. Skipping.")
        return

    print(f"  Target Conv Layer for Grad-CAM: {last_conv_layer.name}")

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output]
    )

    # Sample images from test set
    sample_files = []
    for cls in CLASS_NAMES[:num_samples]:
        cls_folder = TEST_DIR / cls
        files = list(cls_folder.glob("*.*"))
        if files:
            sample_files.append((cls, files[0]))

    fig, axes = plt.subplots(len(sample_files), 3, figsize=(11, 3.5 * len(sample_files)))
    if len(sample_files) == 1:
        axes = np.expand_dims(axes, 0)

    for idx, (true_cls, img_path) in enumerate(sample_files):
        pil_img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
        img_arr = np.expand_dims(np.array(pil_img, dtype=np.float32), 0)

        # Preprocess
        if "efficientnet" in model_name.lower():
            inp = tf.keras.applications.efficientnet.preprocess_input(img_arr)
        elif "mobilenetv2" in model_name.lower():
            inp = tf.keras.applications.mobilenet_v2.preprocess_input(img_arr)
        elif "mobilenet" in model_name.lower():
            inp = tf.keras.applications.mobilenet.preprocess_input(img_arr)
        else:
            inp = img_arr / 255.0

        with tf.GradientTape() as tape:
            conv_outs, preds = grad_model(inp, training=False)
            top_idx = tf.argmax(preds[0])
            pred_conf = float(preds[0][top_idx])
            loss = preds[:, top_idx]

        grads = tape.gradient(loss, conv_outs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outs = conv_outs[0]

        heatmap = conv_outs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        # Overlay
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        superimposed = np.uint8(0.45 * heatmap_color + 0.55 * np.array(pil_img))

        pred_cls = CLASS_NAMES[top_idx]

        # 1. Original
        axes[idx, 0].imshow(pil_img)
        axes[idx, 0].set_title(f"Specimen: {img_path.name}\nTrue: {true_cls}", fontsize=10, fontweight="bold")
        axes[idx, 0].axis("off")

        # 2. Standalone Heatmap
        axes[idx, 1].imshow(heatmap_color)
        axes[idx, 1].set_title("Grad-CAM Salience Activation", fontsize=10, fontweight="bold")
        axes[idx, 1].axis("off")

        # 3. Superimposed Overlay
        axes[idx, 2].imshow(superimposed)
        axes[idx, 2].set_title(f"Predicted: {pred_cls} ({pred_conf*100:.1f}%)", fontsize=10, fontweight="bold",
                               color="green" if pred_cls == true_cls else "red")
        axes[idx, 2].axis("off")

    plt.suptitle(f"Explainable AI (Grad-CAM) Visual Explanations — {model_name}", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    gradcam_save_path = GRADCAM_DIR / f"gradcam_{model_name.lower()}.png"
    plt.savefig(gradcam_save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  [Grad-CAM Saved] {gradcam_save_path.name}")


# ---------------------------------------------------------------------------
# 7. Main Execution Orchestrator
# ---------------------------------------------------------------------------
def run_all_experiments():
    models_to_evaluate = [
        "EfficientNetB0",
        "AlexNet",
        "MobileNet",
        "MobileNetV2",
        "EfficientNetB0_CBAM"
    ]

    results_list = []
    best_acc = -1.0
    best_model_name = ""
    best_model_obj = None

    for name in models_to_evaluate:
        # Clear GPU / session memory between architectures
        tf.keras.backend.clear_session()

        # Train
        model, hist, train_time = train_model(name)

        # Evaluate on untouched test split
        metrics = evaluate_model(model, name, train_time, hist)
        results_list.append(metrics)

        if metrics["test_accuracy"] > best_acc:
            best_acc = metrics["test_accuracy"]
            best_model_name = name
            best_model_obj = model

    # Save complete JSON report
    with open(REPORTS_DIR / "all_models_metrics.json", "w") as f:
        json.dump(results_list, f, indent=4)

    # Build Comparison DataFrame
    summary_rows = []
    for r in results_list:
        summary_rows.append({
            "Model Architecture": r["model_name"],
            "Test Accuracy (%)": round(r["test_accuracy"] * 100, 2),
            "Weighted Precision (%)": round(r["weighted_precision"] * 100, 2),
            "Weighted Recall (%)": round(r["weighted_recall"] * 100, 2),
            "Weighted F1-Score (%)": round(r["weighted_f1"] * 100, 2),
            "Macro F1-Score (%)": round(r["macro_f1"] * 100, 2),
            "Parameters": f"{r['total_parameters']:,}",
            "Model Size (MB)": r["model_size_mb"],
            "Latency (ms)": r["inference_ms"],
            "Training Time (s)": r["train_time_sec"]
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.sort_values(by="Test Accuracy (%)", ascending=False, inplace=True)

    csv_path = REPORTS_DIR / "model_comparison_table.csv"
    md_path = REPORTS_DIR / "model_comparison_table.md"
    excel_path = REPORTS_DIR / "model_comparison_table.xlsx"

    df_summary.to_csv(csv_path, index=False)
    with open(md_path, "w") as f:
        f.write("# Empirical Ore Image Classification Model Comparison\n\n")
        f.write(df_summary.to_markdown(index=False))
    try:
        df_summary.to_excel(excel_path, index=False)
    except Exception:
        pass

    print("\n" + "=" * 75)
    print(" EMPIRICAL MODEL COMPARISON SUMMARY TABLE ")
    print("=" * 75)
    print(df_summary.to_string(index=False))

    # Generate Model Comparison Bar Chart
    plt.figure(figsize=(12, 6))
    models_names = df_summary["Model Architecture"]
    accs = df_summary["Test Accuracy (%)"]
    f1s = df_summary["Weighted F1-Score (%)"]
    x = np.arange(len(models_names))
    width = 0.35

    plt.bar(x - width/2, accs, width, label="Test Accuracy (%)", color="#1f77b4", edgecolor="black", alpha=0.85)
    plt.bar(x + width/2, f1s, width, label="Weighted F1-Score (%)", color="#2ca02c", edgecolor="black", alpha=0.85)

    plt.title("Ore Classification Model Benchmark Comparison (Accuracy & F1-Score)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Model Architecture", fontsize=11, fontweight="bold")
    plt.ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    plt.xticks(x, models_names, rotation=15, ha="right", fontsize=10)
    plt.ylim(50, 100)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5, axis="y")

    for i in range(len(x)):
        plt.text(x[i] - width/2, accs.iloc[i] + 0.6, f"{accs.iloc[i]:.1f}%", ha="center", fontsize=9, fontweight="bold")
        plt.text(x[i] + width/2, f1s.iloc[i] + 0.6, f"{f1s.iloc[i]:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    chart_path = PLOTS_DIR / "model_comparison_barchart.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"\n[Comparison Chart Saved] {chart_path.name}")

    # Generate Grad-CAM on Champion Model
    if best_model_obj is not None:
        run_gradcam(best_model_obj, best_model_name, num_samples=4)

    print("\n" + "=" * 75)
    print(f" EXPERIMENT SUITE COMPLETED! CHAMPION ARCHITECTURE: {best_model_name} ({best_acc*100:.2f}%)")
    print("=" * 75)


if __name__ == "__main__":
    run_all_experiments()
