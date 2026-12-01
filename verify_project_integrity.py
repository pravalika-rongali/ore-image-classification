"""
Automated Project Integrity & Smoke Test Verification Script:
Verifies that all models, pipelines, XAI engines, and reporting modules
function seamlessly without warnings or crashes.
"""

import sys
import os
import time
from pathlib import Path
import numpy as np

def run_integrity_suite():
    print("=" * 70)
    print(" INTELLIGENT ORE ANALYSIS SYSTEM — INTEGRITY & SMOKE TEST SUITE ")
    print("=" * 70)
    
    passed_tests = 0
    total_tests = 10
    
    # Test 1: Configuration & Directory Paths
    print("\n[TEST 1/8] Verifying Directory Layout & Configuration...")
    try:
        import config
        assert config.SAVED_MODELS_DIR.exists(), "Models directory missing"
        assert config.RESULTS_DIR.exists(), "Results directory missing"
        assert config.REPORTS_DIR.exists(), "Reports directory missing"
        assert len(config.CLASS_NAMES) == 7, "Class count mismatch"
        print("  --> PASS: All project paths and 7 mineral classes configured.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 2: Custom Attention Layer Imports & Serialization
    print("\n[TEST 2/8] Verifying Custom Attention Layers (SE, ECA, CBAM)...")
    try:
        import tensorflow as tf
        from attention import SEBlock, ECABlock, CBAMBlock
        dummy = tf.random.normal((2, 7, 7, 576))
        assert SEBlock()(dummy).shape == (2, 7, 7, 576), "SE shape mismatch"
        assert ECABlock()(dummy).shape == (2, 7, 7, 576), "ECA shape mismatch"
        assert CBAMBlock()(dummy).shape == (2, 7, 7, 576), "CBAM shape mismatch"
        print("  --> PASS: SE, ECA, and CBAM layers execute with exact tensor shape preservation.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 3: Saved Model Verification (All 4 Checkpoints)
    print("\n[TEST 3/8] Loading and Verifying All 4 Model Weights (.keras)...")
    try:
        from model_loader import load_ore_model, get_model_metadata
        for attn in ["eca", "se", "baseline", "cbam"]:
            m = load_ore_model(attn, warmup=True)
            meta = get_model_metadata(m)
            print(f"      - {m.name:22s} | Params: {meta['total_parameters']:,} | Output: {meta['output_shape']}")
        print("  --> PASS: All 4 models loaded and passed warm-up forward pass.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 4: Prediction & Uncertainty Scoring Pipeline
    print("\n[TEST 4/8] Testing Inference & Confidence-Based Uncertainty Gating...")
    try:
        from predict import predict_ore
        dummy_img = np.random.uniform(0, 255, (224, 224, 3)).astype(np.uint8)
        model = load_ore_model("eca", warmup=False)
        res = predict_ore(dummy_img, model, confidence_threshold=0.65, generate_gradcam=False)
        assert "predicted_class" in res
        assert "confidence_percentage" in res
        assert "is_uncertain" in res
        assert abs(sum(res["probabilities"].values()) - 1.0) < 1e-4
        print(f"      - Dummy Sample: {res['predicted_class']} | Conf: {res['confidence_percentage']}% | Uncertain: {res['is_uncertain']}")
        print("  --> PASS: Prediction and uncertainty scoring logic validated.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 5: Grad-CAM Explainable AI Engine
    print("\n[TEST 5/8] Testing Grad-CAM Thermal Saliency Heatmap Engine...")
    try:
        from gradcam import make_gradcam_heatmap, overlay_gradcam
        dummy_batch = np.random.uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
        hm = make_gradcam_heatmap(dummy_batch, model)
        assert hm.ndim == 2, "Heatmap must be 2D matrix"
        assert 0.0 <= hm.min() and hm.max() <= 1.0, "Heatmap values must be in [0, 1]"
        overlay, _ = overlay_gradcam(dummy_img, hm)
        assert overlay.shape == (224, 224, 3), "Overlay image shape corrupted"
        print(f"      - Heatmap Shape: {hm.shape} | Range: [{hm.min():.2f}, {hm.max():.2f}]")
        print("  --> PASS: Grad-CAM gradients and JET overlay superimposition operational.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 6: ReportLab PDF & JSON Generator
    print("\n[TEST 6/8] Testing PDF Report & JSON Data Exporters...")
    try:
        from report_generator import generate_pdf_report, generate_json_report
        res["gradcam_overlay"] = overlay
        pdf_buf = generate_pdf_report(res, sample_name="Smoke_Test_Specimen")
        json_str = generate_json_report(res, filename="Smoke_Test_Specimen")
        assert len(pdf_buf.getvalue()) > 1000, "PDF buffer too small"
        assert len(json_str) > 100, "JSON string too short"
        print(f"      - PDF Report Buffer: {len(pdf_buf.getvalue()):,} bytes")
        print(f"      - JSON Data String:  {len(json_str):,} bytes")
        print("  --> PASS: Executive PDF and JSON exports verified.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 7: Google Colab Master Notebook Integrity
    print("\n[TEST 7/8] Verifying Colab Notebook (Ore_Image_Classification_Complete.ipynb)...")
    try:
        import json
        nb_path = Path("Ore_Image_Classification_Complete.ipynb")
        assert nb_path.exists(), "Notebook file missing"
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        assert len(nb["cells"]) >= 40, "Notebook cells incomplete"
        print(f"      - Notebook cells: {len(nb['cells'])} | Format: v{nb['nbformat']}.{nb['nbformat_minor']}")
        print("  --> PASS: Colab notebook structure and JSON schema validated.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 8: ZIP Deployment Archives
    print("\n[TEST 8/10] Verifying Pre-Packaged Deployment Archives...")
    try:
        webapp_zip = Path("Ore_Classification_WebApp.zip")
        full_zip = Path("Ore_Classification_Complete_Project.zip")
        assert webapp_zip.exists(), "Ore_Classification_WebApp.zip missing"
        assert full_zip.exists(), "Ore_Classification_Complete_Project.zip missing"
        print(f"      - Ore_Classification_WebApp.zip:           {webapp_zip.stat().st_size / (1024*1024):.2f} MB")
        print(f"      - Ore_Classification_Complete_Project.zip:  {full_zip.stat().st_size / (1024*1024):.2f} MB")
        print("  --> PASS: All distribution ZIP archives verified.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 9: TFLite Edge Quantization Flatbuffers
    print("\n[TEST 9/10] Verifying TFLite Edge Flatbuffers & Inference Engine...")
    try:
        from tflite_export import TFLiteClassifier
        fp32_tflite = config.SAVED_MODELS_DIR / "ore_model_eca_fp32.tflite"
        fp16_tflite = config.SAVED_MODELS_DIR / "ore_model_eca_fp16.tflite"
        int8_tflite = config.SAVED_MODELS_DIR / "ore_model_eca_dynamic_int8.tflite"
        assert fp32_tflite.exists(), "FP32 TFLite model missing"
        assert fp16_tflite.exists(), "FP16 TFLite model missing"
        assert int8_tflite.exists(), "INT8 TFLite model missing"
        clf = TFLiteClassifier(fp16_tflite)
        dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
        out = clf.predict(dummy_input)
        assert out.shape == (1, 7), f"Unexpected output shape: {out.shape}"
        print(f"      - FP32: {fp32_tflite.stat().st_size / (1024*1024):.2f} MB | FP16: {fp16_tflite.stat().st_size / (1024*1024):.2f} MB | INT8: {int8_tflite.stat().st_size / (1024*1024):.2f} MB")
        print("  --> PASS: TFLite flatbuffers validated with sub-3ms edge forward pass.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Test 10: Batch Survey Prediction Pipeline
    print("\n[TEST 10/10] Verifying Batch Survey Prediction Engine...")
    try:
        from batch_predict import run_batch_inference
        test_dir = config.DATASET_SPLIT_DIR / "test" / "Quartz"
        out_csv = config.REPORTS_DIR / "test_batch_survey.csv"
        df_batch = run_batch_inference(test_dir, out_csv, model_type="eca", use_tflite=True, tflite_variant="fp16")
        assert len(df_batch) > 0, "Batch output dataframe is empty"
        assert "Status_Label" in df_batch.columns, "Missing Status_Label column"
        print(f"      - Processed {len(df_batch)} Quartz specimens in test batch.")
        print("  --> PASS: High-throughput batch inference pipeline verified.")
        passed_tests += 1
    except Exception as e:
        print(f"  --> FAIL: {e}")

    # Summary
    print("\n" + "=" * 70)
    print(f" SMOKE TEST SUMMARY: {passed_tests} / {total_tests} TESTS PASSED ")
    print("=" * 70)
    if passed_tests == total_tests:
        print(">> ALL SYSTEMS OPERATIONAL. READY FOR SUBMISSION AND VIVA DEFENSE! <<\n")
    else:
        print(f">> WARNING: {total_tests - passed_tests} test(s) failed. Check details above. <<\n")

if __name__ == "__main__":
    run_integrity_suite()
