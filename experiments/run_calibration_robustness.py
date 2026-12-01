"""
Calibration and robustness experiments on the five saved checkpoints (no retraining).

For each model in outputs/saved_models (the checkpoints behind outputs/reports):
  1. Re-evaluate on the 143-image test set and check accuracy matches all_models_metrics.json.
  2. Calibration: fit a temperature T on the VALIDATION set only (L-BFGS-B on NLL), then report
     ECE / NLL / accuracy on the TEST set before and after scaling, reliability diagrams, and
     selective prediction (reject confidence < 0.65) before and after.
  3. Robustness: accuracy under 13 synthetic image degradations (src/evaluation/robustness.py).

Outputs go to outputs/experiments/ only; nothing existing is overwritten.
Usage:  .venv\\Scripts\\python.exe experiments\\run_calibration_robustness.py [--models A B ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

import run_full_comparison_experiments  # noqa: F401  registers the CBAMBlock layer for loading
from src.data.dataset_loader import create_data_generators
from src.evaluation.calibration import (TemperatureScaler, compute_ece, evaluate_selective_prediction,
                                        plot_reliability_diagram)
from src.evaluation.robustness import (evaluate_robustness_benchmark, plot_degradation_curves,
                                       plot_robustness_comparison)
from src.utils.config_loader import load_config

MODELS = ["EfficientNetB0", "EfficientNetB0_CBAM", "MobileNetV2", "MobileNet", "AlexNet"]
OUT = ROOT / "outputs" / "experiments"
SEED = 42
THRESHOLD = 0.65


def nll(probs, labels):
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0))))


def predict(model, gen):
    gen.reset()
    probs = model.predict(gen, verbose=0)
    return probs, gen.classes.astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--skip-robustness", action="store_true")
    args = ap.parse_args()

    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    cfg = load_config()
    classes = cfg["dataset"]["classes"]
    saved = json.loads((ROOT / "outputs/reports/all_models_metrics.json").read_text())
    saved_acc = {m["model_name"]: m["test_accuracy"] for m in saved}
    (OUT / "calibration").mkdir(parents=True, exist_ok=True)
    (OUT / "robustness").mkdir(parents=True, exist_ok=True)

    cal_rows, sel_rows, rob_tables, repro = [], [], [], []
    for name in args.models:
        t0 = time.perf_counter()
        _, val_gen, test_gen = create_data_generators(name, cfg)
        assert list(test_gen.class_indices) == classes, "class order mismatch"
        # Use the checkpoint that produced the reported metrics. For the pretrained models that is
        # *_best.keras; for AlexNet the reported 60.84% comes from *_final.keras (early stopping restored
        # the best-val-loss weights, while *_best.keras holds the best-val-accuracy epoch).
        for suffix in ("best", "final"):
            ckpt = ROOT / "outputs/saved_models" / f"{name}_{suffix}.keras"
            print(f"\n=== {name}: loading {ckpt.name}", flush=True)
            model = keras.models.load_model(ckpt, compile=False)
            test_p, test_y = predict(model, test_gen)
            acc = float(np.mean(test_p.argmax(1) == test_y))
            if abs(acc - saved_acc[name]) < 1e-6:
                break
            print(f"  {ckpt.name} gives {acc * 100:.2f}%, not the reported {saved_acc[name] * 100:.2f}%", flush=True)
        val_p, val_y = predict(model, val_gen)
        repro.append({"Model": name, "Checkpoint": ckpt.name, "Saved test accuracy (%)": round(saved_acc[name] * 100, 2),
                      "Re-evaluated test accuracy (%)": round(acc * 100, 2),
                      "Match": abs(acc - saved_acc[name]) < 1e-6})
        print(f"  test accuracy {acc * 100:.2f}% (saved {saved_acc[name] * 100:.2f}%)", flush=True)

        # --- calibration: fit T on validation, evaluate on test
        scaler = TemperatureScaler()
        T = scaler.fit(np.log(np.clip(val_p, 1e-12, 1.0)), val_y)
        test_cal = scaler.predict_calibrated(np.log(np.clip(test_p, 1e-12, 1.0)))
        ece_b = compute_ece(test_p, test_y)[0]
        ece_a = compute_ece(test_cal, test_y)[0]
        plot_reliability_diagram(test_p, test_cal, test_y, name, OUT / "calibration" / f"reliability_{name}.png")
        cal_rows.append({"Model": name, "Fitted temperature T": round(T, 3),
                         "Test accuracy (%)": round(acc * 100, 2),
                         "ECE before (%)": round(ece_b * 100, 2), "ECE after (%)": round(ece_a * 100, 2),
                         "NLL before": round(nll(test_p, test_y), 4), "NLL after": round(nll(test_cal, test_y), 4),
                         "Mean confidence before (%)": round(float(test_p.max(1).mean()) * 100, 2),
                         "Mean confidence after (%)": round(float(test_cal.max(1).mean()) * 100, 2)})
        for label, p in (("uncalibrated", test_p), ("temperature-scaled", test_cal)):
            r = evaluate_selective_prediction(p, test_y, THRESHOLD)
            sel_rows.append({"Model": name, "Probabilities": label, "Threshold": THRESHOLD,
                             "Coverage (%)": round(r["coverage_percentage"], 2),
                             "Rejected (%)": round(r["rejection_percentage"], 2),
                             "Accuracy on accepted (%)": round(r["accuracy_on_accepted"], 2),
                             "Accuracy, all images (%)": round(r["raw_accuracy"], 2)})
        print(f"  T={T:.3f}  ECE {ece_b * 100:.2f}% -> {ece_a * 100:.2f}%", flush=True)

        # --- robustness
        if not args.skip_robustness:
            np.random.seed(SEED)
            df = evaluate_robustness_benchmark(model, name, Path(cfg["dataset"]["test_dir"]), classes, cfg)
            rob_tables.append(df)
            print(df[["Stress Condition", f"{name} Accuracy (%)"]].to_string(index=False), flush=True)
        print(f"  done in {time.perf_counter() - t0:.0f}s", flush=True)
        keras.backend.clear_session()

    pd.DataFrame(repro).to_csv(OUT / "reproduction_check.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration" / "calibration_summary.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "calibration" / "selective_prediction.csv", index=False)
    if rob_tables:
        merged = rob_tables[0]
        for df in rob_tables[1:]:
            merged = merged.merge(df, on=["Stress Condition", "Perturbation Type", "Severity"])
        merged.to_csv(OUT / "robustness" / "robustness_summary.csv", index=False)
        plot_robustness_comparison(merged, OUT / "robustness" / "robustness_comparison.png")
        plot_degradation_curves(merged, OUT / "robustness" / "jpeg_resolution_curves.png")
    meta = {"seed": SEED, "threshold": THRESHOLD, "models": args.models,
            "protocol": "T fitted on validation set (138 images) by NLL minimisation; all metrics on test set "
                        "(143 images); ECE with 10 equal-width bins; robustness noise seeded with 42.",
            "tensorflow": tf.__version__}
    (OUT / "run_info.json").write_text(json.dumps(meta, indent=1))
    print("\nALL DONE ->", OUT)


if __name__ == "__main__":
    main()
