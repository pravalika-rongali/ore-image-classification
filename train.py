"""
Training and Evaluation Pipeline for Intelligent Ore Image Analysis:
- Supports 4 attention variants: Baseline (none), SE, ECA, CBAM
- 2-Stage Transfer Learning: Head warmup followed by Backbone fine-tuning
- Evaluates on independent test set: Accuracy, Precision, Recall, F1, Confusion Matrix
- Saves trained models, training curves, confusion matrices, and JSON metric summaries
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for generating figures
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

import config
from data_utils import prepare_dataset_splits, load_datasets, get_test_labels_and_predictions
from model import build_ore_classifier, prepare_for_finetuning, get_model_summary_dict


def plot_and_save_training_curves(history_phase1: dict, history_phase2: Optional[dict], output_path: Path):
    """Generates and saves combined training and validation loss & accuracy curves."""
    acc = history_phase1.get("accuracy", [])
    val_acc = history_phase1.get("val_accuracy", [])
    loss = history_phase1.get("loss", [])
    val_loss = history_phase1.get("val_loss", [])

    if history_phase2:
        acc = acc + history_phase2.get("accuracy", [])
        val_acc = val_acc + history_phase2.get("val_accuracy", [])
        loss = loss + history_phase2.get("loss", [])
        val_loss = val_loss + history_phase2.get("val_loss", [])

    epochs_range = range(1, len(acc) + 1)
    phase1_len = len(history_phase1.get("accuracy", []))

    plt.figure(figsize=(14, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy", color="#1f77b4", lw=2)
    plt.plot(epochs_range, val_acc, label="Validation Accuracy", color="#ff7f0e", lw=2)
    if history_phase2 and phase1_len < len(acc):
        plt.axvline(x=phase1_len, color="grey", linestyle="--", label="Fine-Tuning Start")
    plt.title("Model Accuracy Across Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=":", alpha=0.6)

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss", color="#1f77b4", lw=2)
    plt.plot(epochs_range, val_loss, label="Validation Loss", color="#ff7f0e", lw=2)
    if history_phase2 and phase1_len < len(loss):
        plt.axvline(x=phase1_len, color="grey", linestyle="--", label="Fine-Tuning Start")
    plt.title("Model Loss Across Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[train] Training curves saved to {output_path}")


def plot_and_save_confusion_matrix(cm: np.ndarray, class_names: list, output_path: Path, model_name: str):
    """Generates and saves a publication-quality confusion matrix heatmap."""
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        linewidths=0.5,
        linecolor="#dddddd"
    )
    plt.title(f"Test Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Mineral Class", fontsize=11, labelpad=8)
    plt.ylabel("True Mineral Class", fontsize=11, labelpad=8)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[train] Confusion matrix saved to {output_path}")


def train_single_model(
    attention_type: str = "se",
    epochs_phase1: int = config.EPOCHS_PHASE1,
    epochs_phase2: int = config.EPOCHS_PHASE2,
    batch_size: int = config.BATCH_SIZE,
    lr_phase1: float = config.LR_PHASE1,
    lr_phase2: float = config.LR_PHASE2,
    unfreeze_layers: int = 35,
    augment: bool = True
) -> Dict[str, Any]:
    """
    Executes complete 2-phase training and evaluation for one attention configuration.
    """
    print("\n" + "=" * 70)
    print(f" STARTING EXPERIMENT: MobileNetV3 + Attention '{attention_type.upper()}' ")
    print("=" * 70)

    # 1. Load data
    train_ds, val_ds, test_ds = load_datasets(
        split_dir=config.DATASET_SPLIT_DIR,
        batch_size=batch_size,
        img_size=config.IMG_SIZE,
        augment=augment
    )

    # 2. Build model
    model = build_ore_classifier(
        attention_type=attention_type,
        num_classes=config.NUM_CLASSES,
        input_shape=config.INPUT_SHAPE,
        dropout_rate=config.DROPOUT_RATE,
        l2_reg=config.L2_REG,
        weights="imagenet"
    )

    summary_info = get_model_summary_dict(model)
    print(f"[train] Architecture initialized: {summary_info['model_name']}")
    print(f"[train] Total Params: {summary_info['total_params']:,} | Trainable: {summary_info['trainable_params']:,}")

    # File paths for saving
    model_save_path = config.SAVED_MODELS_DIR / f"ore_model_{attention_type}.keras"
    curves_save_path = config.RESULTS_DIR / f"curves_{attention_type}.png"
    cm_save_path = config.RESULTS_DIR / f"confusion_matrix_{attention_type}.png"
    metrics_save_path = config.RESULTS_DIR / f"metrics_{attention_type}.json"
    history_save_path = config.RESULTS_DIR / f"history_{attention_type}.json"

    # Loss with label smoothing to discourage overconfident calibrations
    loss_fn = CategoricalCrossentropy(label_smoothing=0.05)

    # Compile Phase 1 (Transfer Learning: Classification Head only)
    model.compile(
        optimizer=Adam(learning_rate=lr_phase1),
        loss=loss_fn,
        metrics=["accuracy"]
    )

    callbacks_phase1 = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    ]

    print(f"\n--- Phase 1: Training Classification Head ({epochs_phase1} epochs, LR={lr_phase1}) ---")
    start_time_p1 = time.time()
    hist_p1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_phase1,
        callbacks=callbacks_phase1,
        verbose=1
    )
    duration_p1 = time.time() - start_time_p1

    # Phase 2 (Fine-tuning backbone)
    hist_p2 = None
    if epochs_phase2 > 0:
        print(f"\n--- Phase 2: Fine-Tuning Top {unfreeze_layers} Layers ({epochs_phase2} epochs, LR={lr_phase2}) ---")
        model = prepare_for_finetuning(model, unfreeze_layers=unfreeze_layers)
        model.compile(
            optimizer=Adam(learning_rate=lr_phase2),
            loss=loss_fn,
            metrics=["accuracy"]
        )

        callbacks_phase2 = [
            EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1)
        ]

        start_time_p2 = time.time()
        hist_p2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_phase2,
            callbacks=callbacks_phase2,
            verbose=1
        )
        duration_p2 = time.time() - start_time_p2
    else:
        duration_p2 = 0.0

    # Save trained model
    model.save(model_save_path)
    print(f"[train] Trained model saved successfully to: {model_save_path}")

    # Plot curves
    p1_history_dict = {k: [float(v) for v in vals] for k, vals in hist_p1.history.items()}
    p2_history_dict = {k: [float(v) for v in vals] for k, vals in hist_p2.history.items()} if hist_p2 else None
    plot_and_save_training_curves(p1_history_dict, p2_history_dict, curves_save_path)

    # 3. Evaluate on independent Test Set
    print("\n--- Evaluating on Independent Test Set ---")
    eval_start = time.time()
    true_classes, pred_classes, pred_probs = get_test_labels_and_predictions(model, test_ds)
    eval_duration = time.time() - eval_start
    latency_per_sample_ms = (eval_duration / len(true_classes)) * 1000.0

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
    print("\nClassification Report:\n", report_text)

    # Confusion Matrix
    cm = confusion_matrix(true_classes, pred_classes)
    plot_and_save_confusion_matrix(cm, config.CLASS_NAMES, cm_save_path, f"MobileNetV3 + {attention_type.upper()}")

    # Compute confidence calibration and average confidence
    max_probs = np.max(pred_probs, axis=1)
    correct_mask = (true_classes == pred_classes)
    avg_conf_correct = float(np.mean(max_probs[correct_mask])) if np.any(correct_mask) else 0.0
    avg_conf_incorrect = float(np.mean(max_probs[~correct_mask])) if np.any(~correct_mask) else 0.0

    metrics_summary = {
        "attention_type": attention_type,
        "model_name": summary_info["model_name"],
        "total_params": int(summary_info["total_params"]),
        "trainable_params": int(summary_info["trainable_params"]),
        "test_accuracy": float(report_dict["accuracy"]),
        "test_macro_precision": float(report_dict["macro avg"]["precision"]),
        "test_macro_recall": float(report_dict["macro avg"]["recall"]),
        "test_macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "test_weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "per_class_metrics": {
            cls: {
                "precision": float(report_dict[cls]["precision"]),
                "recall": float(report_dict[cls]["recall"]),
                "f1_score": float(report_dict[cls]["f1-score"]),
                "support": int(report_dict[cls]["support"])
            }
            for cls in config.CLASS_NAMES
        },
        "average_confidence_correct": avg_conf_correct,
        "average_confidence_incorrect": avg_conf_incorrect,
        "inference_latency_ms": round(latency_per_sample_ms, 2),
        "training_time_phase1_sec": round(duration_p1, 2),
        "training_time_phase2_sec": round(duration_p2, 2),
        "saved_model_file": str(model_save_path.name)
    }

    # Save metrics JSON
    with open(metrics_save_path, "w") as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"[train] Metrics summary saved to: {metrics_save_path}")

    # Save history JSON
    combined_history = {
        "phase1": p1_history_dict,
        "phase2": p2_history_dict
    }
    with open(history_save_path, "w") as f:
        json.dump(combined_history, f, indent=4)

    return metrics_summary


def main():
    parser = argparse.ArgumentParser(description="Train Ore Classification Models with Attention")
    parser.add_argument(
        "--attention",
        type=str,
        default="all",
        choices=["baseline", "se", "eca", "cbam", "all"],
        help="Attention mechanism to train ('baseline', 'se', 'eca', 'cbam', or 'all')"
    )
    parser.add_argument("--epochs1", type=int, default=config.EPOCHS_PHASE1, help="Epochs for Phase 1")
    parser.add_argument("--epochs2", type=int, default=config.EPOCHS_PHASE2, help="Epochs for Phase 2")
    parser.add_argument("--batch_size", type=int, default=config.BATCH_SIZE, help="Batch size")
    parser.add_argument("--force_split", action="store_true", help="Recreate dataset splits")
    args = parser.parse_args()

    # Step 1: Ensure dataset split is ready
    prepare_dataset_splits(force_recreate=args.force_split)

    # Step 2: Determine configs to run
    if args.attention == "all":
        attention_configs = ["baseline", "se", "eca", "cbam"]
    else:
        attention_configs = [args.attention]

    results = {}
    for attn in attention_configs:
        res = train_single_model(
            attention_type=attn,
            epochs_phase1=args.epochs1,
            epochs_phase2=args.epochs2,
            batch_size=args.batch_size
        )
        results[attn] = res

    print("\n" + "=" * 70)
    print(" ALL EXPERIMENTS COMPLETE ")
    print("=" * 70)
    for attn, res in results.items():
        print(f"[{attn.upper():8s}] Test Acc: {res['test_accuracy']*100:.2f}% | F1: {res['test_macro_f1']*100:.2f}% | Params: {res['total_params']:,}")


if __name__ == "__main__":
    main()
