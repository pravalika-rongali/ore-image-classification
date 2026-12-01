"""
Ensemble + test-time augmentation (TTA) from the saved checkpoints (no retraining).

Protocol (no test-set peeking):
  1. Predict validation and test images with every pretrained model, on the image and its horizontal mirror.
  2. For every combination of models (and with / without TTA), average the softmax probabilities and score it on the
     VALIDATION set only.
  3. Pick the configuration with the best validation accuracy (ties: higher validation macro F1, then fewer models).
  4. Report that single configuration on the TEST set, next to the best single model.
Outputs: outputs/experiments/ensemble/
"""
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras

from src.data.dataset_loader import create_data_generators
from src.models.attention import CBAMBlock
from src.utils.config_loader import load_config

MODELS = {"EfficientNetB0": "EfficientNetB0_best.keras", "EfficientNetB0_CBAM": "EfficientNetB0_CBAM_best.keras",
          "MobileNetV2": "MobileNetV2_best.keras", "MobileNet": "MobileNet_best.keras"}
OUT = ROOT / "outputs" / "experiments" / "ensemble"
OUT.mkdir(parents=True, exist_ok=True)


def collect(gen):
    gen.reset()
    xs, ys = [], []
    for _ in range(len(gen)):
        x, y = next(gen)
        xs.append(x); ys.append(y.argmax(1))
    return np.concatenate(xs), np.concatenate(ys)


def main():
    cfg = load_config()
    classes = cfg["dataset"]["classes"]
    P = {}   # P[(model, split, tta)] = probabilities
    y = {}
    for name, ck in MODELS.items():
        model = keras.models.load_model(ROOT / "outputs/saved_models" / ck, custom_objects={"CBAMBlock": CBAMBlock},
                                        compile=False)
        _, val_gen, test_gen = create_data_generators(name, cfg)
        for split, gen in (("val", val_gen), ("test", test_gen)):
            X, y[split] = collect(gen)
            p = model.predict(X, batch_size=16, verbose=0)
            p_flip = model.predict(X[:, :, ::-1, :], batch_size=16, verbose=0)
            P[(name, split, False)] = p
            P[(name, split, True)] = (p + p_flip) / 2
            print(f"{name:20s} {split:4s} acc={accuracy_score(y[split], p.argmax(1)) * 100:.2f}  "
                  f"tta={accuracy_score(y[split], P[(name, split, True)].argmax(1)) * 100:.2f}", flush=True)
        keras.backend.clear_session()

    rows = []
    names = list(MODELS)
    for k in range(1, len(names) + 1):
        for combo in itertools.combinations(names, k):
            for tta in (False, True):
                r = {"Models": " + ".join(combo), "n_models": k, "TTA": tta}
                for split in ("val", "test"):
                    p = np.mean([P[(m, split, tta)] for m in combo], axis=0)
                    r[f"{split}_acc"] = accuracy_score(y[split], p.argmax(1)) * 100
                    r[f"{split}_macro_f1"] = f1_score(y[split], p.argmax(1), average="macro") * 100
                rows.append(r)
    df = pd.DataFrame(rows)
    df.round(2).to_csv(OUT / "all_combinations.csv", index=False)

    best = df.sort_values(["val_acc", "val_macro_f1", "n_models"], ascending=[False, False, True]).iloc[0]
    combo = best["Models"].split(" + ")
    p_test = np.mean([P[(m, "test", bool(best["TTA"]))] for m in combo], axis=0)
    pred = p_test.argmax(1)
    single = df[(df.n_models == 1) & (~df.TTA)].sort_values("val_acc", ascending=False).iloc[0]
    summary = {
        "selection": "highest validation accuracy (ties: validation macro F1, then fewer models); test used once",
        "chosen_models": combo, "tta_horizontal_flip": bool(best["TTA"]),
        "val_accuracy": round(float(best["val_acc"]), 2), "val_macro_f1": round(float(best["val_macro_f1"]), 2),
        "test_accuracy": round(accuracy_score(y["test"], pred) * 100, 2),
        "test_macro_f1": round(f1_score(y["test"], pred, average="macro") * 100, 2),
        "test_weighted_f1": round(f1_score(y["test"], pred, average="weighted") * 100, 2),
        "best_single_by_val": {"model": single["Models"], "val_acc": round(float(single["val_acc"]), 2),
                               "test_acc": round(float(single["test_acc"]), 2)},
        "all_four_tta_test_accuracy": round(float(df[(df.n_models == 4) & df.TTA]["test_acc"].iloc[0]), 2),
        "per_class": classification_report(y["test"], pred, target_names=classes, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y["test"], pred).tolist(),
    }
    (OUT / "best_ensemble.json").write_text(json.dumps(summary, indent=1))
    print("\nTop 8 by validation accuracy:")
    print(df.sort_values(["val_acc", "val_macro_f1"], ascending=False).head(8).round(2).to_string(index=False))
    print("\nCHOSEN:", json.dumps({k: v for k, v in summary.items() if k not in ("per_class", "confusion_matrix")}, indent=1))


if __name__ == "__main__":
    main()
