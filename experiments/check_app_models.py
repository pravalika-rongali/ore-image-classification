"""Reproduce the Streamlit app's load -> predict -> Grad-CAM path for every model and report errors."""
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from tensorflow import keras

from src.data.dataset_loader import get_preprocessing_function
from src.explainability.gradcam import create_gradcam_overlay, generate_gradcam
from src.models.attention import CBAMBlock

MODELS = [("EfficientNetB0", "EfficientNetB0_best.keras"), ("MobileNetV2", "MobileNetV2_best.keras"),
          ("EfficientNetB0_CBAM", "EfficientNetB0_CBAM_best.keras"), ("MobileNet", "MobileNet_best.keras"),
          ("AlexNet", "AlexNet_final.keras")]
only = sys.argv[1:]
img = np.array(Image.open(ROOT / "dataset_split_70_15_15/test/bornite/0015.jpg").convert("RGB").resize((224, 224)),
               dtype=np.float32)
for tag, ck in MODELS:
    if only and tag not in only:
        continue
    print(f"\n=== {tag} ({ck})", flush=True)
    for step in ("load", "predict", "gradcam"):
        try:
            if step == "load":
                model = keras.models.load_model(ROOT / "outputs/saved_models" / ck, custom_objects={"CBAMBlock": CBAMBlock})
                print(f"  load ok: {model.name}, {type(model).__name__}, {len(model.layers)} layers")
            elif step == "predict":
                prep, rescale = get_preprocessing_function(tag)
                x = prep(np.expand_dims(img.copy(), 0)) if prep is not None else np.expand_dims(img * rescale, 0)
                p = model.predict(x, verbose=0)[0]
                print(f"  predict ok: top = {int(p.argmax())} ({p.max() * 100:.1f}%)")
            else:
                hm, k = generate_gradcam(x, model, pred_index=int(p.argmax()))
                create_gradcam_overlay(np.uint8(img), hm)
                print(f"  gradcam ok: heatmap {hm.shape}, range {hm.min():.2f}-{hm.max():.2f}")
        except Exception as e:
            print(f"  {step} FAILED: {type(e).__name__}: {str(e)[:400]}")
            traceback.print_exc(limit=3)
            break
