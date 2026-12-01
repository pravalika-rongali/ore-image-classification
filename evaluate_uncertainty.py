"""
Confidence-Based Uncertainty Detection and Out-Of-Distribution (OOD) Evaluation:
- Evaluates Experiment 7 (Confidence threshold rejection trade-offs)
- Evaluates Experiment 8 (Unknown / OOD rejection rate vs False Acceptance Rate)
- Sweeps threshold tau from 0.30 to 0.95
- Plots calibration curve, risk-coverage trade-off, and rejection rates
"""

import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import config
from data_utils import load_datasets
from predict import load_trained_model


def generate_synthetic_ood_samples(num_samples: int = 50, img_size: tuple = config.IMG_SIZE) -> np.ndarray:
    """
    Generates synthetic out-of-distribution (OOD) test images:
    - Gaussian white noise
    - High-frequency perlin-like textures
    - Solid / gradient color blocks
    Used to test whether the classifier flags unfamiliar non-mineral inputs.
    """
    ood_images = []
    h, w = img_size

    for i in range(num_samples):
        mode = i % 4
        if mode == 0:
            # Pure Gaussian noise
            img = np.random.normal(128, 50, (h, w, 3)).clip(0, 255)
        elif mode == 1:
            # Color gradient
            x = np.linspace(0, 255, w)
            y = np.linspace(0, 255, h)
            xx, yy = np.meshgrid(x, y)
            img = np.stack([xx, yy, 255 - xx], axis=-1)
        elif mode == 2:
            # Random geometric color blobs
            img = np.zeros((h, w, 3), dtype=np.float32)
            for _ in range(6):
                cx, cy = np.random.randint(20, w-20), np.random.randint(20, h-20)
                r = np.random.randint(15, 60)
                col = np.random.uniform(50, 250, 3)
                y_grid, x_grid = np.ogrid[:h, :w]
                mask = ((x_grid - cx)**2 + (y_grid - cy)**2) <= r**2
                img[mask] = col
        else:
            # Uniform monochrome
            col = np.random.uniform(20, 240, 3)
            img = np.ones((h, w, 3), dtype=np.float32) * col

        ood_images.append(img.astype(np.float32))

    return np.array(ood_images)


def evaluate_uncertainty_thresholds(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    thresholds: np.ndarray = np.linspace(0.30, 0.95, 14)
) -> Dict[str, Any]:
    """
    Sweeps confidence threshold tau and computes:
    - Rejection Rate
    - Accuracy on Retained Samples
    - False Rejection of correct predictions
    - True Rejection of incorrect predictions
    """
    # 1. In-distribution test evaluation
    all_true = []
    for _, y in test_ds:
        all_true.append(y.numpy())
    all_true = np.vstack(all_true)
    true_labels = np.argmax(all_true, axis=1)

    pred_probs = model.predict(test_ds, verbose=0)
    pred_labels = np.argmax(pred_probs, axis=1)
    max_confidences = np.max(pred_probs, axis=1)

    is_correct = (true_labels == pred_labels)
    total_test_samples = len(true_labels)

    # 2. Out-of-distribution evaluation
    ood_images = generate_synthetic_ood_samples(num_samples=100)
    ood_preds = model.predict(ood_images, verbose=0)
    ood_max_confs = np.max(ood_preds, axis=1)

    sweep_results = []
    for tau in thresholds:
        tau = float(tau)
        # In-distribution
        retained_mask = (max_confidences >= tau)
        rejected_mask = ~retained_mask

        num_retained = int(np.sum(retained_mask))
        num_rejected = int(np.sum(rejected_mask))

        acc_retained = float(np.mean(is_correct[retained_mask])) if num_retained > 0 else 1.0
        rejection_rate = num_rejected / total_test_samples

        # Rejection of wrong predictions (desired)
        wrong_mask = ~is_correct
        wrong_rejected_pct = float(np.mean(rejected_mask[wrong_mask])) if np.any(wrong_mask) else 1.0

        # False Rejection of correct predictions (undesired)
        correct_rejected_pct = float(np.mean(rejected_mask[is_correct])) if np.any(is_correct) else 0.0

        # OOD Rejection (desired)
        ood_rejected_pct = float(np.mean(ood_max_confs < tau))

        sweep_results.append({
            "threshold": round(tau, 3),
            "retained_count": num_retained,
            "rejected_count": num_rejected,
            "rejection_rate_percent": round(rejection_rate * 100, 2),
            "accuracy_on_retained_percent": round(acc_retained * 100, 2),
            "error_rejection_rate_percent": round(wrong_rejected_pct * 100, 2),
            "false_rejection_rate_percent": round(correct_rejected_pct * 100, 2),
            "ood_rejection_rate_percent": round(ood_rejected_pct * 100, 2),
        })

    return {
        "total_test_samples": total_test_samples,
        "total_ood_samples": len(ood_images),
        "in_distribution_mean_confidence": float(np.mean(max_confidences)),
        "in_distribution_correct_mean_conf": float(np.mean(max_confidences[is_correct])),
        "in_distribution_error_mean_conf": float(np.mean(max_confidences[~is_correct])) if np.any(~is_correct) else 0.0,
        "ood_mean_confidence": float(np.mean(ood_max_confs)),
        "threshold_sweep": sweep_results
    }


def plot_uncertainty_analysis(results: Dict[str, Any], output_path: Path, model_name: str):
    """Plots threshold sweep trade-off curves."""
    sweep = results["threshold_sweep"]
    taus = [item["threshold"] for item in sweep]
    acc_retained = [item["accuracy_on_retained_percent"] for item in sweep]
    rejection_rate = [item["rejection_rate_percent"] for item in sweep]
    ood_rejection = [item["ood_rejection_rate_percent"] for item in sweep]
    err_rejection = [item["error_rejection_rate_percent"] for item in sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: Accuracy vs Rejection Rate (Risk-Coverage)
    ax1.plot(taus, acc_retained, marker="o", color="#1b9e77", lw=2, label="Accuracy on Retained Samples (%)")
    ax1.plot(taus, rejection_rate, marker="s", color="#d95f02", lw=2, label="In-Distribution Rejection Rate (%)")
    ax1.axvline(x=config.DEFAULT_CONFIDENCE_THRESHOLD, color="red", linestyle="--", label=f"Default Threshold (τ={config.DEFAULT_CONFIDENCE_THRESHOLD})")
    ax1.set_title("Selective Classification Accuracy vs Rejection", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Confidence Threshold (τ)", fontsize=11)
    ax1.set_ylabel("Percentage (%)", fontsize=11)
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="center left")

    # Panel 2: OOD & Error Rejection Capability
    ax2.plot(taus, ood_rejection, marker="^", color="#7570b3", lw=2, label="Unknown / OOD Rejection Rate (%)")
    ax2.plot(taus, err_rejection, marker="d", color="#e7298a", lw=2, label="Misclassification Rejection Rate (%)")
    ax2.axvline(x=config.DEFAULT_CONFIDENCE_THRESHOLD, color="red", linestyle="--", label=f"Default Threshold (τ={config.DEFAULT_CONFIDENCE_THRESHOLD})")
    ax2.set_title("Unknown & Error Detection Capability", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Confidence Threshold (τ)", fontsize=11)
    ax2.set_ylabel("Rejection Percentage (%)", fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right")

    plt.suptitle(f"Confidence-Based Uncertainty Evaluation — {model_name}", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[uncertainty] Analysis plot saved to: {output_path}")


def main():
    print("[uncertainty] Running Confidence-Based Uncertainty & OOD Experiment...")
    # Load dataset
    _, _, test_ds = load_datasets(batch_size=config.BATCH_SIZE, augment=False)

    # Load model (prefer 'se')
    try:
        model = load_trained_model("se")
        model_name = "MobileNetV3 + SE"
    except Exception:
        available = list(config.SAVED_MODELS_DIR.glob("*.keras"))
        if not available:
            print("[uncertainty] No saved model found. Please train a model first (`python train.py`).")
            return
        model = load_trained_model(available[0])
        model_name = available[0].stem

    results = evaluate_uncertainty_thresholds(model, test_ds)

    json_path = config.RESULTS_DIR / "uncertainty_analysis.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"[uncertainty] Quantitative results saved to: {json_path}")

    plot_path = config.RESULTS_DIR / "uncertainty_threshold_analysis.png"
    plot_uncertainty_analysis(results, plot_path, model_name)

    print("\n--- Summary of Findings ---")
    print(f"Mean Confidence on Correct Test Samples:   {results['in_distribution_correct_mean_conf']*100:.2f}%")
    print(f"Mean Confidence on Misclassified Samples: {results['in_distribution_error_mean_conf']*100:.2f}%")
    print(f"Mean Confidence on Unknown / OOD Samples: {results['ood_mean_confidence']*100:.2f}%")


if __name__ == "__main__":
    main()
