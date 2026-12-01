"""
Batch Prediction & Geological Survey Pipeline:
- Scans an input folder containing mineral/ore specimen images
- Runs inference using either Keras (.keras) or high-speed TFLite (.tflite) models
- Applies confidence-based uncertainty rejection (gating threshold τ)
- Generates an annotated CSV summary report, class distribution statistics, and an executive text log
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from PIL import Image

import config
from model_loader import load_ore_model
from tflite_export import TFLiteClassifier


def run_batch_inference(
    input_dir: Path,
    output_csv: Path,
    model_type: str = "eca",
    use_tflite: bool = True,
    tflite_variant: str = "fp16",
    confidence_threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD
) -> pd.DataFrame:
    """
    Executes high-throughput batch classification across a directory of images.
    """
    input_dir = Path(input_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Gather image files
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    image_paths = [p for p in input_dir.rglob("*.*") if p.suffix.lower() in extensions]

    if not image_paths:
        print(f"[batch_predict] Warning: No images found in {input_dir}")
        return pd.DataFrame()

    print(f"\n{'='*70}")
    print(f" BATCH ORE SPECIMEN CLASSIFICATION & SURVEY PIPELINE ")
    print(f"{'='*70}")
    print(f"Input Directory:      {input_dir}")
    print(f"Total Specimen Images: {len(image_paths)}")
    print(f"Inference Engine:     {'TFLite (' + tflite_variant.upper() + ')' if use_tflite else 'Keras Full'}")
    print(f"Confidence Threshold:  tau = {confidence_threshold:.2f}")

    # Initialize Model / Engine
    if use_tflite:
        tflite_file = config.SAVED_MODELS_DIR / f"ore_model_{model_type}_{tflite_variant}.tflite"
        if not tflite_file.exists():
            # Fallback to fp32 or dynamic int8
            candidates = list(config.SAVED_MODELS_DIR.glob(f"ore_model_{model_type}*.tflite"))
            if not candidates:
                raise FileNotFoundError(f"No TFLite models found in {config.SAVED_MODELS_DIR}")
            tflite_file = candidates[0]
        print(f"Loading TFLite Flatbuffer: {tflite_file.name}")
        classifier = TFLiteClassifier(tflite_file)
        predict_fn = lambda arr: classifier.predict(arr)[0]
    else:
        print(f"Loading Keras Model: ore_model_{model_type}.keras")
        model = load_ore_model(model_type)
        predict_fn = lambda arr: model.predict(arr, verbose=0)[0]

    records = []
    start_total_time = time.perf_counter()

    for idx, img_path in enumerate(image_paths, 1):
        try:
            pil_img = Image.open(img_path).convert("RGB").resize(config.IMG_SIZE)
            arr = np.expand_dims(np.array(pil_img, dtype=np.float32), 0)
        except Exception as e:
            print(f"[{idx}/{len(image_paths)}] Skipping corrupted file {img_path.name}: {e}")
            continue

        t0 = time.perf_counter()
        raw_probs = predict_fn(arr)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        top_idx = int(np.argmax(raw_probs))
        top_conf = float(raw_probs[top_idx])
        pred_mineral = config.CLASS_NAMES[top_idx]
        is_uncertain = top_conf < confidence_threshold
        status_label = config.UNCERTAIN_LABEL if is_uncertain else pred_mineral

        # Top 2 margin (prediction margin)
        sorted_probs = sorted(raw_probs, reverse=True)
        margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else top_conf

        record = {
            "Specimen_Filename": img_path.name,
            "Relative_Path": str(img_path.relative_to(input_dir)),
            "Status_Label": status_label,
            "Predicted_Mineral": pred_mineral,
            "Confidence": round(top_conf, 4),
            "Confidence_Percent": round(top_conf * 100, 2),
            "Is_Uncertain": is_uncertain,
            "Top2_Margin": round(margin, 4),
            "Latency_ms": round(latency_ms, 2)
        }

        # Append individual class probabilities
        for c_idx, c_name in enumerate(config.CLASS_NAMES):
            record[f"P_{c_name}"] = round(float(raw_probs[c_idx]), 4)

        records.append(record)

        if idx % 25 == 0 or idx == len(image_paths):
            print(f"  Processed {idx}/{len(image_paths)} specimens... ({idx/len(image_paths)*100:.1f}%)")

    total_duration = time.perf_counter() - start_total_time
    df = pd.DataFrame(records)

    # Save CSV Report
    df.to_csv(output_csv, index=False)
    print(f"\n[Export Success] Batch analysis saved to: {output_csv}")

    # Summary Statistics
    total = len(df)
    uncertain_count = int(df["Is_Uncertain"].sum()) if total > 0 else 0
    accepted_count = total - uncertain_count
    avg_latency = df["Latency_ms"].mean() if total > 0 else 0.0

    print(f"\n{'='*70}")
    print(f" BATCH SURVEY SUMMARY STATISTICS ")
    print(f"{'='*70}")
    print(f"Total Processed:       {total}")
    print(f"Accepted Predictions:  {accepted_count} ({accepted_count/total*100:.1f}%)")
    print(f"Uncertain / Flagged:   {uncertain_count} ({uncertain_count/total*100:.1f}%) [tau = {confidence_threshold:.2f}]")
    print(f"Mean Latency:          {avg_latency:.2f} ms per specimen")
    print(f"Total Batch Runtime:   {total_duration:.2f} seconds")
    print(f"\nClass Breakdown (Accepted Specimens):")
    if accepted_count > 0:
        class_counts = df[~df["Is_Uncertain"]]["Predicted_Mineral"].value_counts()
        for m_name, count in class_counts.items():
            print(f"  - {m_name:<15}: {count:>3} samples ({count/accepted_count*100:.1f}%)")
    print(f"{'='*70}\n")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Ore Specimen Inference")
    parser.add_argument("--input-dir", type=str, default=str(config.DATASET_SPLIT_DIR / "test"), help="Directory containing images")
    parser.add_argument("--output-csv", type=str, default=str(config.REPORTS_DIR / "batch_survey_report.csv"), help="Output CSV path")
    parser.add_argument("--model", type=str, default="eca", help="Attention variant (baseline, se, eca, cbam)")
    parser.add_argument("--use-tflite", action="store_true", default=True, help="Use TFLite runtime instead of Keras")
    parser.add_argument("--variant", type=str, default="fp16", help="TFLite precision (fp32, fp16, dynamic_int8)")
    parser.add_argument("--threshold", type=float, default=config.DEFAULT_CONFIDENCE_THRESHOLD, help="Confidence threshold τ")

    args = parser.parse_args()
    run_batch_inference(
        input_dir=Path(args.input_dir),
        output_csv=Path(args.output_csv),
        model_type=args.model,
        use_tflite=args.use_tflite,
        tflite_variant=args.variant,
        confidence_threshold=args.threshold
    )
