"""
Environmental Robustness Benchmarking for Ore Image Classification.
Tests model accuracy under 18 synthetic image degradations (plus the clean baseline):
- Gaussian noise (sensor noise)
- Brightness shifts (lighting changes)
- Contrast reduction (haze)
- Gaussian blur (motion / focus)
- JPEG compression (quality 50 / 20 / 10)
- Resolution reduction (1/2, 1/4, 1/8, then scaled back up)
These are artificial changes applied to the test images, not real field photographs.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

from src.data.dataset_loader import get_preprocessing_function
from src.utils.config_loader import load_config


def apply_perturbation(img: np.ndarray, pert_type: str, severity: float) -> np.ndarray:
    """
    Applies synthetic physical perturbation to an image [0, 255] float/uint8.
    """
    img_float = img.astype(np.float32)

    if pert_type == "gaussian_noise":
        noise = np.random.normal(0, severity * 255.0, img.shape)
        perturbed = np.clip(img_float + noise, 0, 255)
    elif pert_type == "brightness":
        perturbed = np.clip(img_float + (severity * 255.0), 0, 255)
    elif pert_type == "contrast":
        mean = np.mean(img_float, axis=(0, 1), keepdims=True)
        perturbed = np.clip((img_float - mean) * severity + mean, 0, 255)
    elif pert_type == "blur":
        k = int(severity)
        if k % 2 == 0:
            k += 1
        perturbed = cv2.GaussianBlur(img_float, (k, k), 0)
    elif pert_type == "jpeg":
        # JPEG compression artefacts (phone uploads, messaging apps); severity = JPEG quality 1-100
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.clip(img_float, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(severity)])
        perturbed = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)
    elif pert_type == "resolution":
        # Low-resolution camera / distant specimen: shrink by `severity` (e.g. 0.25) and scale back up
        h, w = img_float.shape[:2]
        small = cv2.resize(img_float, (max(1, int(w * severity)), max(1, int(h * severity))), interpolation=cv2.INTER_AREA)
        perturbed = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        perturbed = img_float

    return perturbed.astype(np.float32)


def evaluate_robustness_benchmark(
    model: keras.Model,
    model_name: str,
    test_dir: Path,
    classes: List[str],
    config: Dict = None
) -> pd.DataFrame:
    """
    Evaluates model accuracy across 12 distinct environmental stress configurations.
    """
    if config is None:
        config = load_config()

    prep_fn, rescale = get_preprocessing_function(model_name)

    # Gather test images and labels
    img_paths = []
    labels = []
    for class_idx, c in enumerate(classes):
        c_dir = test_dir / c
        for p in c_dir.glob("*.*"):
            img_paths.append(p)
            labels.append(class_idx)

    labels = np.array(labels)
    N = len(img_paths)

    # Load raw images
    raw_images = []
    for p in img_paths:
        img = keras.preprocessing.image.load_img(p, target_size=(224, 224))
        raw_images.append(keras.preprocessing.image.img_to_array(img))
    raw_images = np.array(raw_images)

    stress_tests = [
        ("Clean Baseline", "none", 0.0),
        ("Noise (Mild)", "gaussian_noise", 0.02),
        ("Noise (Moderate)", "gaussian_noise", 0.05),
        ("Noise (Severe)", "gaussian_noise", 0.10),
        ("Darkened (-30%)", "brightness", -0.30),
        ("Dimmed (-15%)", "brightness", -0.15),
        ("Brightened (+15%)", "brightness", 0.15),
        ("Saturated (+30%)", "brightness", 0.30),
        ("Dust Haze (Low Contrast 0.5x)", "contrast", 0.50),
        ("Dust Haze (Mid Contrast 0.75x)", "contrast", 0.75),
        ("Conveyor Blur (3x3)", "blur", 3),
        ("Conveyor Blur (5x5)", "blur", 5),
        ("Severe Vibration Blur (7x7)", "blur", 7),
        ("JPEG Quality 50", "jpeg", 50),
        ("JPEG Quality 20", "jpeg", 20),
        ("JPEG Quality 10", "jpeg", 10),
        ("Resolution 1/2", "resolution", 0.5),
        ("Resolution 1/4", "resolution", 0.25),
        ("Resolution 1/8", "resolution", 0.125),
    ]

    records = []
    for test_label, pert_type, severity in stress_tests:
        perturbed_batch = np.zeros_like(raw_images)
        for i in range(N):
            perturbed_batch[i] = apply_perturbation(raw_images[i], pert_type, severity)

        # Apply model-specific preprocessing
        if prep_fn is not None:
            prepped_batch = prep_fn(perturbed_batch.copy())
        elif rescale is not None:
            prepped_batch = perturbed_batch * rescale
        else:
            prepped_batch = perturbed_batch

        preds = model.predict(prepped_batch, batch_size=16, verbose=0)
        acc = float(np.mean(np.argmax(preds, axis=1) == labels) * 100.0)

        records.append({
            "Stress Condition": test_label,
            "Perturbation Type": pert_type,
            "Severity": severity,
            f"{model_name} Accuracy (%)": round(acc, 2)
        })

    return pd.DataFrame(records)


def plot_degradation_curves(df_robustness: pd.DataFrame, output_path: Path):
    """Accuracy vs JPEG quality and vs resolution factor (clean images shown at quality 100 / factor 1)."""
    acc_cols = [c for c in df_robustness.columns if "Accuracy" in c]
    clean = df_robustness[df_robustness["Perturbation Type"] == "none"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, kind, clean_x, xlabel, title in (
            (axes[0], "jpeg", 100, "JPEG quality", "Accuracy vs JPEG compression"),
            (axes[1], "resolution", 1.0, "Resolution factor (1 = original)", "Accuracy vs image resolution")):
        part = df_robustness[df_robustness["Perturbation Type"] == kind].copy()
        if part.empty:
            continue
        xs = [clean_x] + list(part["Severity"])
        for col in acc_cols:
            ys = [float(clean[col].iloc[0])] + list(part[col])
            order = np.argsort(xs)
            ax.plot(np.array(xs)[order], np.array(ys)[order], marker="o", linewidth=2,
                    label=col.replace(" Accuracy (%)", ""))
        if kind == "resolution":
            ax.set_xscale("log", base=2)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_ylim([0, 100])
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_robustness_comparison(df_robustness: pd.DataFrame, output_path: Path):
    """Plots robustness degradation profiles across tested models."""
    plt.figure(figsize=(12, 6))
    conditions = df_robustness["Stress Condition"]

    acc_cols = [c for c in df_robustness.columns if "Accuracy" in c]
    for col in acc_cols:
        model_name = col.replace(" Accuracy (%)", "")
        plt.plot(conditions, df_robustness[col], marker="o", linewidth=2, label=model_name)

    plt.xticks(rotation=45, ha="right")
    plt.title("Test accuracy under synthetic image degradations")
    plt.xlabel("Stress Condition")
    plt.ylabel("Test Accuracy (%)")
    plt.ylim([0, 100])
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
