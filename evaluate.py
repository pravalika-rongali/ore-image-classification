"""
Standalone Model Evaluation Module for Ore Image Classification:
- Evaluates any saved trained model checkpoint on the independent test set
- Computes Test Loss, Accuracy, Macro/Weighted Precision, Recall, F1-Score
- Generates Scikit-learn Classification Report
- Computes and saves Confusion Matrix heatmap
- Measures average inference latency per sample
- Saves results to JSON and CSV
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

import config
from data_utils import load_datasets, get_test_labels_and_predictions
from predict import load_trained_model


def evaluate_model_checkpoint(
    model_identifier: str = "se",
    batch_size: int = config.BATCH_SIZE,
    output_dir: Path = config.RESULTS_DIR
) -> Dict[str, Any]:
    """
    Loads a model and thoroughly evaluates it on the test set.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[evaluate] Loading model: '{model_identifier}'...")
    model = load_trained_model(model_identifier)

    print("[evaluate] Loading test dataset...")
    _, _, test_ds = load_datasets(
        split_dir=config.DATASET_SPLIT_DIR,
        batch_size=batch_size,
        img_size=config.IMG_SIZE,
        augment=False
    )

    print("[evaluate] Running inference on test dataset...")
    start_eval = time.time()
    true_classes, pred_classes, pred_probs = get_test_labels_and_predictions(model, test_ds)
    eval_duration = time.time() - start_eval
    latency_ms = (eval_duration / len(true_classes)) * 1000.0

    # Classification Metrics
    report_dict = classification_report(
        true_classes,
        pred_classes,
        target_names=config.CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )
    report_text = classification_report(
        true_classes,
        pred_classes,
        target_names=config.CLASS_NAMES,
        zero_division=0
    )
    print("\n" + "=" * 65)
    print(f" TEST EVALUATION REPORT — {model.name} ")
    print("=" * 65)
    print(report_text)

    # Confusion Matrix
    cm = confusion_matrix(true_classes, pred_classes)
    cm_path = output_dir / f"eval_confusion_matrix_{model_identifier}.png"
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=config.CLASS_NAMES,
        yticklabels=config.CLASS_NAMES,
        cbar=True,
        linewidths=0.5
    )
    plt.title(f"Test Confusion Matrix ({model.name})", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Mineral", fontsize=11)
    plt.ylabel("True Mineral", fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[evaluate] Confusion matrix plot saved to: {cm_path}")

    # Confidence analysis
    max_probs = np.max(pred_probs, axis=1)
    correct_mask = (true_classes == pred_classes)
    avg_conf_correct = float(np.mean(max_probs[correct_mask])) if np.any(correct_mask) else 0.0
    avg_conf_incorrect = float(np.mean(max_probs[~correct_mask])) if np.any(~correct_mask) else 0.0

    eval_summary = {
        "model_name": model.name,
        "model_identifier": model_identifier,
        "test_accuracy": float(report_dict["accuracy"]),
        "macro_precision": float(report_dict["macro avg"]["precision"]),
        "macro_recall": float(report_dict["macro avg"]["recall"]),
        "macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "average_confidence_correct": avg_conf_correct,
        "average_confidence_incorrect": avg_conf_incorrect,
        "latency_per_sample_ms": round(latency_ms, 2),
        "total_test_samples": len(true_classes),
        "per_class": {
            cls: {
                "precision": float(report_dict[cls]["precision"]),
                "recall": float(report_dict[cls]["recall"]),
                "f1": float(report_dict[cls]["f1-score"]),
                "samples": int(report_dict[cls]["support"])
            }
            for cls in config.CLASS_NAMES
        }
    }

    # Save JSON summary
    summary_path = output_dir / f"eval_summary_{model_identifier}.json"
    with open(summary_path, "w") as f:
        json.dump(eval_summary, f, indent=4)
    print(f"[evaluate] Evaluation summary saved to: {summary_path}")

    return eval_summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate Trained Ore Classifier")
    parser.add_argument(
        "--model",
        type=str,
        default="se",
        help="Attention type or path to saved model (e.g. 'se', 'eca', 'cbam', 'baseline')"
    )
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE, help="Batch size")
    args = parser.parse_args()

    evaluate_model_checkpoint(args.model, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
