"""
Unknown-input (out-of-distribution) test for the main models of the 70/15/15 study.

Inputs that are not ore:
  * 100 synthetic images, made the same way as in evaluate_uncertainty.py (noise, colour gradient, colour blobs,
    plain colour), with a fixed seed;
  * 2 real photographs that are not minerals (scikit-learn sample images: a building and a flower).
For every model the maximum softmax probability is compared with the 65% threshold used by the app.
Also reports the AUROC of "max probability" for separating the 143 test ore images from the unknown inputs, and the
validation accuracy of each reported model (needed for a like-for-like comparison on the same split).
Output: outputs/experiments/review/ood_main_models.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image
from sklearn.datasets import load_sample_images
from sklearn.metrics import accuracy_score, roc_auc_score
from tensorflow import keras

from src.data.dataset_loader import create_data_generators, get_preprocessing_function
from src.models.attention import CBAMBlock
from src.utils.config_loader import load_config

MODELS = {"EfficientNetB0": "EfficientNetB0_best.keras", "MobileNetV2": "MobileNetV2_best.keras",
          "MobileNet": "MobileNet_best.keras", "EfficientNetB0_CBAM": "EfficientNetB0_CBAM_best.keras"}
TAU = 0.65
OUT = ROOT / "outputs" / "experiments" / "review"
OUT.mkdir(parents=True, exist_ok=True)


def synthetic(n=100, size=224, seed=42):
    rng = np.random.default_rng(seed)
    imgs = []
    for i in range(n):
        mode = i % 4
        if mode == 0:
            img = rng.normal(128, 50, (size, size, 3)).clip(0, 255)
        elif mode == 1:
            x = np.linspace(0, 255, size)
            xx, yy = np.meshgrid(x, x)
            img = np.stack([xx, yy, 255 - xx], axis=-1)
        elif mode == 2:
            img = np.zeros((size, size, 3))
            yg, xg = np.ogrid[:size, :size]
            for _ in range(6):
                cx, cy, r = rng.integers(20, size - 20), rng.integers(20, size - 20), rng.integers(15, 60)
                img[((xg - cx) ** 2 + (yg - cy) ** 2) <= r ** 2] = rng.uniform(50, 250, 3)
        else:
            img = np.ones((size, size, 3)) * rng.uniform(20, 240, 3)
        imgs.append(img.astype(np.float32))
    return np.stack(imgs)


def real_non_ore(size=224):
    return np.stack([np.asarray(Image.fromarray(im).resize((size, size)), dtype=np.float32)
                     for im in load_sample_images().images])


def collect(gen):
    gen.reset()
    xs, ys = [], []
    for _ in range(len(gen)):
        x, y = next(gen)
        xs.append(x); ys.append(y.argmax(1))
    return np.concatenate(xs), np.concatenate(ys)


def main():
    cfg = load_config()
    syn, real = synthetic(), real_non_ore()
    res, maxp_test_all, maxp_unk_all = {}, {}, {}
    for name, ck in MODELS.items():
        model = keras.models.load_model(ROOT / "outputs/saved_models" / ck, custom_objects={"CBAMBlock": CBAMBlock},
                                        compile=False)
        _, val_gen, test_gen = create_data_generators(name, cfg)
        Xv, yv = collect(val_gen)
        Xt, yt = collect(test_gen)
        prep, rescale = get_preprocessing_function(name)
        f = (lambda a: prep(a.copy())) if prep is not None else (lambda a: a * rescale)
        p_test = model.predict(Xt, verbose=0)
        p_syn = model.predict(f(syn), verbose=0)
        p_real = model.predict(f(real), verbose=0)
        m_test, m_syn, m_real = p_test.max(1), p_syn.max(1), p_real.max(1)
        res[name] = {
            "val_accuracy": round(accuracy_score(yv, model.predict(Xv, verbose=0).argmax(1)) * 100, 2),
            "test_accuracy": round(accuracy_score(yt, p_test.argmax(1)) * 100, 2),
            "test_accepted_percent": round(float((m_test >= TAU).mean()) * 100, 2),
            "synthetic_accepted_percent": round(float((m_syn >= TAU).mean()) * 100, 1),
            "synthetic_mean_confidence": round(float(m_syn.mean()) * 100, 1),
            "real_non_ore_confidence": [round(float(v) * 100, 1) for v in m_real],
            "real_non_ore_predicted": [cfg["dataset"]["classes"][int(k)] for k in p_real.argmax(1)],
            "auroc_test_vs_synthetic": round(float(roc_auc_score(
                np.r_[np.ones(len(m_test)), np.zeros(len(m_syn))], np.r_[m_test, m_syn])), 3),
        }
        maxp_test_all[name], maxp_unk_all[name] = p_test, p_syn
        print(name, res[name], flush=True)
        keras.backend.clear_session()
    out = {"threshold": TAU, "n_synthetic": int(len(syn)), "n_real_non_ore": int(len(real)), "models": res}
    (OUT / "ood_main_models.json").write_text(json.dumps(out, indent=1))
    print("saved", OUT / "ood_main_models.json")


if __name__ == "__main__":
    main()
