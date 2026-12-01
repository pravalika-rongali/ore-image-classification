"""
Calibration and Uncertainty Quantification Engine for Ore Image Classification.
Calculates Expected Calibration Error (ECE), Brier Score, Post-Hoc Temperature Scaling,
and Selective Prediction Rejection Thresholds.
"""

import sys
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss


def compute_ece(probs: np.ndarray, labels: np.ndarray, num_bins: int = 10) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Expected Calibration Error (ECE) and binning statistics.
    ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_confs = []
    bin_accs = []
    bin_counts = []

    for lower, upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > lower) & (confidences <= upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(acc_in_bin - conf_in_bin) * prop_in_bin
            bin_accs.append(acc_in_bin)
            bin_confs.append(conf_in_bin)
            bin_counts.append(np.sum(in_bin))
        else:
            bin_accs.append(0.0)
            bin_confs.append((lower + upper) / 2.0)
            bin_counts.append(0)

    return float(ece), np.array(bin_accs), np.array(bin_confs), np.array(bin_counts)


class TemperatureScaler:
    """
    Post-hoc temperature scaling to calibrate confidence probabilities.
    Scales logits z by T: p_i = softmax(z_i / T).
    """

    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits: np.ndarray, labels: np.ndarray):
        """
        Finds optimal temperature T that minimizes Negative Log Likelihood (NLL).
        """
        def nll_objective(t_arr):
            t = t_arr[0]
            scaled = logits / t
            # Stable log-softmax
            scaled_max = np.max(scaled, axis=1, keepdims=True)
            log_sum_exp = scaled_max + np.log(np.sum(np.exp(scaled - scaled_max), axis=1, keepdims=True))
            log_probs = scaled - log_sum_exp
            # Gather correct class log-probs
            nll = -np.mean(log_probs[np.arange(len(labels)), labels])
            return nll

        res = minimize(nll_objective, x0=[1.5], bounds=[(0.05, 10.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        return self.temperature

    def predict_calibrated(self, logits: np.ndarray) -> np.ndarray:
        """Applies learned temperature to scale logits and returns calibrated probabilities."""
        scaled = logits / self.temperature
        scaled_max = np.max(scaled, axis=1, keepdims=True)
        exp_scaled = np.exp(scaled - scaled_max)
        return exp_scaled / np.sum(exp_scaled, axis=1, keepdims=True)


def plot_reliability_diagram(
    probs_uncal: np.ndarray,
    probs_cal: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    output_path: Path
):
    """Generates before vs after reliability diagrams."""
    ece_before, accs_b, confs_b, _ = compute_ece(probs_uncal, labels)
    ece_after, accs_a, confs_a, _ = compute_ece(probs_cal, labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bins = np.linspace(0.05, 0.95, len(accs_b))

    # Before Calibration
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    axes[0].bar(bins, accs_b, width=0.08, alpha=0.7, color="#d9534f", edgecolor="black", label="Outputs")
    axes[0].set_title(f"{model_name} Uncalibrated (ECE: {ece_before*100:.2f}%)")
    axes[0].set_xlabel("Confidence")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])
    axes[0].legend()
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # After Calibration
    axes[1].plot([0, 1], [0, 1], "--", color="gray", label="Perfect Calibration")
    axes[1].bar(bins, accs_a, width=0.08, alpha=0.7, color="#5cb85c", edgecolor="black", label="Calibrated")
    axes[1].set_title(f"{model_name} Calibrated (ECE: {ece_after*100:.2f}%)")
    axes[1].set_xlabel("Confidence")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1])
    axes[1].legend()
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()
    return ece_before, ece_after


def evaluate_selective_prediction(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.65
) -> Dict[str, float]:
    """
    Evaluates classification performance when low-confidence samples (< threshold)
    are rejected for human geologist review.
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)

    accepted = confidences >= threshold
    rejected = ~accepted

    coverage = float(np.mean(accepted))
    accuracy_raw = float(np.mean(predictions == labels))

    if np.sum(accepted) > 0:
        accuracy_accepted = float(np.mean(predictions[accepted] == labels[accepted]))
    else:
        accuracy_accepted = 0.0

    return {
        "raw_accuracy": accuracy_raw * 100.0,
        "rejection_threshold": threshold,
        "coverage_percentage": coverage * 100.0,
        "rejection_percentage": (1.0 - coverage) * 100.0,
        "accuracy_on_accepted": accuracy_accepted * 100.0,
        "accuracy_gain": (accuracy_accepted - accuracy_raw) * 100.0
    }
