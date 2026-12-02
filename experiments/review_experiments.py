"""
Extra experiments for the review of the presentation (the reported models are not changed).

  cw     : class weights ("balanced": n_samples / (n_classes * n_class)) in both training phases, otherwise
           exactly the same two-phase training as run_full_comparison_experiments.py
  base   : the same training without class weights (fair baseline, same fresh-process seed)
  long   : AlexNet from scratch trained longer: up to 60 epochs, early stopping patience 10

Each configuration should run in its own fresh process (seed 42), e.g.
  python experiments/review_experiments.py MobileNetV2 cw
Results: outputs/experiments/review/<model>_<config>.json (models are saved there too, not in saved_models/).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras
from tensorflow.keras import callbacks, layers, optimizers

import run_full_comparison_experiments as R   # same seed (42), generators, builders and epoch limits

OUT = ROOT / "outputs" / "experiments" / "review"
OUT.mkdir(parents=True, exist_ok=True)


def balanced_weights(gen):
    counts = np.bincount(gen.classes, minlength=gen.num_classes)
    w = len(gen.classes) / (gen.num_classes * counts)
    return {i: float(v) for i, v in enumerate(w)}, counts.tolist()


def train_transfer(name, use_cw, double_scaling=False, fine_tune=True):
    # double_scaling=True reproduces the old mistake: pixels divided by 255 before EfficientNet, which divides again.
    # The AlexNet generators give exactly that input (rescale=1/255, same augmentation, same split).
    tr, va, te = R.get_generators("AlexNet" if double_scaling else name)
    cw, counts = balanced_weights(tr) if use_cw else (None, np.bincount(tr.classes).tolist())
    builders = {"EfficientNetB0": lambda: R.build_efficientnet(with_cbam=False), "MobileNetV2": R.build_mobilenetv2,
                "MobileNet": R.build_mobilenet}
    model, base = builders[name]()
    unfreeze = 25 if name == "MobileNet" else 30
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(tr, validation_data=va, epochs=R.EPOCHS_PHASE1, class_weight=cw, verbose=2,
                   callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)])
    if not fine_tune:
        hist = {k: h1.history[k] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
        return model, te, va, hist, {"class_weights": cw, "train_counts": counts, "phase1_epochs": len(h1.history["loss"]),
                                     "double_scaling": double_scaling, "fine_tune": False}
    base.trainable = True
    for layer in base.layers[:-unfreeze]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(tr, validation_data=va, epochs=R.EPOCHS_PHASE2, class_weight=cw, verbose=2,
                   callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                              callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)])
    hist = {k: h1.history[k] + h2.history[k] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
    return model, te, va, hist, {"class_weights": cw, "train_counts": counts, "phase1_epochs": len(h1.history["loss"]),
                                 "double_scaling": double_scaling, "fine_tune": True}


def train_alexnet_long():
    tr, va, te = R.get_generators("AlexNet")
    model = R.build_alexnet()
    model.compile(optimizer=optimizers.Adam(learning_rate=1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
    h = model.fit(tr, validation_data=va, epochs=60, verbose=2,
                  callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                             callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6)])
    hist = {k: h.history[k] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
    vl = hist["val_loss"]
    return model, te, va, hist, {"max_epochs": 60, "best_val_loss_epoch": int(np.argmin(vl)) + 1}


def main():
    name, config = sys.argv[1], sys.argv[2]
    t0 = time.time()
    if config == "long":
        model, te, va, hist, info = train_alexnet_long()
    elif config.startswith("abl_"):   # ablation: abl_<bug|fix><1|2>  (scaling mistake or not, phase 1 only or both)
        model, te, va, hist, info = train_transfer(name, use_cw=False, double_scaling=config[4:7] == "bug",
                                                   fine_tune=config.endswith("2"))
    else:
        model, te, va, hist, info = train_transfer(name, use_cw=(config == "cw"))
    va.reset()
    info["val_accuracy"] = round(accuracy_score(va.classes, model.predict(va, verbose=0).argmax(1)) * 100, 2)
    te.reset()
    probs = model.predict(te, verbose=0)
    y, pred = te.classes, probs.argmax(1)
    classes = list(te.class_indices)
    rep = classification_report(y, pred, target_names=classes, output_dict=True, zero_division=0)
    res = {"model": name, "config": config, "train_seconds": round(time.time() - t0),
           "epochs_run": len(hist["loss"]), "final_train_accuracy": round(hist["accuracy"][-1] * 100, 2),
           "test_accuracy": round(accuracy_score(y, pred) * 100, 2),
           "macro_f1": round(f1_score(y, pred, average="macro") * 100, 2),
           "weighted_f1": round(f1_score(y, pred, average="weighted") * 100, 2),
           "per_class_recall": {c: round(rep[c]["recall"] * 100, 1) for c in classes},
           "per_class_f1": {c: round(rep[c]["f1-score"] * 100, 1) for c in classes},
           "confusion_matrix": confusion_matrix(y, pred).tolist(), "history": hist, **info}
    (OUT / f"{name}_{config}.json").write_text(json.dumps(res, indent=1))
    model.save(OUT / f"{name}_{config}.keras")
    print("RESULT", json.dumps({k: res[k] for k in ("model", "config", "val_accuracy", "test_accuracy", "macro_f1",
                                                       "epochs_run", "final_train_accuracy", "train_seconds")}))


if __name__ == "__main__":
    main()
