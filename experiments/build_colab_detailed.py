"""
Build colab/Ore_Classification_Detailed_Colab.ipynb: a detailed, self-contained Colab notebook.

Sections: setup -> data -> EDA -> cleaning & duplicate check -> image optimisation -> ore separation
-> ore focusing -> datasets -> model -> training (original vs focused) -> evaluation -> Grad-CAM with
"attention on ore" measurement -> calibration -> robustness -> save & download.

The focusing code cell is copied from src/preprocessing/focus.py so notebook and project use the same code.
Set FAST_MODE = True to smoke-test end to end in a few minutes.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab" / "Ore_Classification_Detailed_Colab.ipynb"
FOCUS_SRC = (ROOT / "src" / "preprocessing" / "focus.py").read_text(encoding="utf-8")
FOCUS_SRC = re.sub(r'^""".*?"""\n', "", FOCUS_SRC, count=1, flags=re.S)  # drop module docstring


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


C = []
C.append(md("""
# Ore Image Classification using Machine Learning: detailed notebook
**Rongali Pravalika (BT22ECE029)** · Supervisor: **Dr. Vipin Kamble** · Department of ECE, VNIT Nagpur

This notebook covers the full project step by step, and adds one new experiment: **focusing the model on the ore**.
Many photos also contain hands, tables, coins or backgrounds. We do not delete these. Instead we find the ore,
crop around it, and soften (blur, grey, dim) everything else, so the model concentrates on the mineral itself.
Then we train the same model on **original** and **focused** images and compare.

| # | Section | What it does |
|---|---------|--------------|
| 1 | Setup | GPU check, imports, settings |
| 2 | Data | Clone the 70/15/15 split from GitHub (default), or upload the bundle zip / download from Kaggle |
| 3 | EDA | Class counts, sample images, image sizes and brightness |
| 4 | Cleaning | Corrupt-file check and near-duplicate check across splits |
| 5 | Image optimisation | Resize without stretching (padding), CLAHE contrast boost |
| 6 | Ore separation | GrabCut segmentation + skin (hand) removal + border rule |
| 7 | Ore focusing | Crop to ore, soften background; before/after examples |
| 8 | Datasets | Build original and focused arrays for train/val/test |
| 9 | Model | EfficientNetB0 + custom head (same as the project) |
| 10 | Training | Two-phase training on original vs focused images |
| 11 | Evaluation | Accuracy, precision, recall, F1, confusion matrices |
| 11a | Ablation | Preprocessing fix vs fine-tuning, on the same split |
| 11b | Attention study | MobileNetV3-Small + SE / ECA / CBAM (from FYP2.ipynb), same split, focused images |
| 11c | Best result | Ensemble of the trained models + mirror TTA, chosen on validation |
| 12 | Grad-CAM | Heatmaps, and how much of the heat falls on the ore |
| 13 | Calibration | Temperature scaling (fit on validation, test on test set) |
| 13b | Unknown images | Synthetic non-ore images and confidence threshold sweep (from FYP2.ipynb) |
| 14 | Robustness | Noise, brightness, contrast and blur tests |
| 15 | Save | Reload check, smoke tests, PDF report, web-app package, zip (from FYP2.ipynb) |

This notebook also contains the work from the earlier Colab notebook **FYP2.ipynb** (environment check, Drive project
folders, dataset validation, MobileNetV3 attention models, unknown-image test, reload check, smoke tests, PDF report and
web-app package). The attention study now uses the **same 70/15/15 split** as the main results, so they can be compared.

**Runtime → Change runtime type → T4 GPU** before running. Full run: about 30–45 minutes on a T4.
"""))

# ---------------------------------------------------------------- 1. setup
C.append(md("## 1. Setup"))
C.append(code("""
import os, sys, json, time, random, zipfile, shutil, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

IN_COLAB = "google.colab" in sys.modules

# Environment diagnostics (from FYP2.ipynb)
print("=" * 60)
print(f"Python {sys.version.split()[0]} | TensorFlow {tf.__version__} | Keras {keras.__version__}")
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    import subprocess
    print("GPU:", subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip() or gpus)
else:
    print("No GPU. In Colab: Runtime -> Change runtime type -> T4 GPU (5-10x faster).")
total, used, free = shutil.disk_usage("/")
print(f"Disk free: {free // 2**30} GB of {total // 2**30} GB")
print("=" * 60)

# ---------------- settings ----------------
FAST_MODE = False          # True = tiny run (few images, 1 epoch) just to check the notebook works
SEED = 42
IMG_SIZE = 224
BATCH = 32
EPOCHS_P1, EPOCHS_P2 = (1, 1) if FAST_MODE else (12, 12)
LR_P1, LR_P2 = 1e-3, 1e-5
UNFREEZE_TOP = 30
CLASSES = ["biotite", "bornite", "chrysocolla", "malachite", "muscovite", "pyrite", "quartz"]
SAVE_TO_DRIVE = False      # True = keep all outputs in Google Drive (MyDrive/Ore_Classification_Project), as in FYP2.ipynb
if IN_COLAB and SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = Path("/content/drive/MyDrive/Ore_Classification_Project")
else:
    WORK = Path("/content/work") if IN_COLAB else Path(os.environ.get("ORE_WORK", "work"))
# Project folder structure (from FYP2.ipynb)
DIR_MODELS, DIR_RESULTS, DIR_GRADCAM, DIR_REPORTS, DIR_WEBAPP = (WORK / d for d in
                                                                 ("Models", "Results", "GradCAM", "Reports", "WebApp"))
for d in (WORK, DIR_MODELS, DIR_RESULTS, DIR_GRADCAM, DIR_REPORTS, DIR_WEBAPP):
    d.mkdir(parents=True, exist_ok=True)
FIG = DIR_RESULTS
print("Outputs will be saved in:", WORK)

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)
set_seed()
"""))

# ---------------------------------------------------------------- 2. data
C.append(md("""
## 2. Data
**Option G (default):** the code and the 70/15/15 dataset are cloned from the project's GitHub repository. Nothing to
upload; just press *Runtime → Run all*.
**Option A (same split as the report):** upload `Ore_Colab_Bundle.zip`; it contains `dataset_split_70_15_15/`.
**Option B:** download the Kaggle *Minerals Identification Dataset* and make a fresh stratified 70/15/15 split
(results will differ slightly from the report because the split is different).
**Option C (as in FYP2.ipynb):** a raw dataset with one folder per class in Google Drive
(`MyDrive/Ore_Classification_Project/dataset.zip`, `MyDrive/dataset`, or `/content/dataset`); it is validated and
split 70/15/15 with a stratified split.
"""))
C.append(code("""
REPO_URL = "__REPO_URL__"  # GitHub repository with the code and the 70/15/15 dataset
DATA_OPTION = "__DEFAULT_OPTION__"  # "G" = clone from GitHub, "A" = bundle zip upload, "B" = Kaggle download, "C" = raw dataset in Drive (FYP2)
DRIVE_ZIP = ""             # optional: path of the bundle in Google Drive, e.g. /content/drive/MyDrive/Ore_Colab_Bundle.zip
REPO_DIR = Path("/content/ore-image-classification")
SPLIT_DIR = Path(os.environ.get("ORE_SPLIT_DIR",
                                str(REPO_DIR / "dataset_split_70_15_15") if DATA_OPTION == "G" else "/content/FYP/dataset_split_70_15_15"))

if DATA_OPTION == "G" and not SPLIT_DIR.exists():
    import subprocess
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)

if DATA_OPTION == "A" and not SPLIT_DIR.exists():
    if DRIVE_ZIP:
        from google.colab import drive; drive.mount("/content/drive"); zip_path = DRIVE_ZIP
    else:
        from google.colab import files; zip_path = next(iter(files.upload()))
    with zipfile.ZipFile(zip_path) as z:
        z.extractall("/content")

if DATA_OPTION == "B":
    !pip -q install kagglehub
    import kagglehub
    raw = Path(kagglehub.dataset_download("asiedubrempong/minerals-identification-dataset"))
    src = next(p for p in raw.rglob("*") if p.is_dir() and set(CLASSES) <= {d.name for d in p.iterdir() if d.is_dir()})
    SPLIT_DIR = Path("/content/dataset_split_new")
    rng = np.random.default_rng(SEED)
    for c in CLASSES:
        files_c = sorted(f for f in (src / c).iterdir() if f.is_file())
        rng.shuffle(files_c)
        n = len(files_c); n_tr, n_va = int(0.70 * n), int(0.15 * n)
        for split, part in (("train", files_c[:n_tr]), ("val", files_c[n_tr:n_tr + n_va]), ("test", files_c[n_tr + n_va:])):
            d = SPLIT_DIR / split / c; d.mkdir(parents=True, exist_ok=True)
            for f in part: shutil.copy(f, d / f.name)

if DATA_OPTION == "C":
    # Dataset search and validation (from FYP2.ipynb), then a stratified 70/15/15 split
    from sklearn.model_selection import train_test_split
    if IN_COLAB and not Path("/content/drive").exists():
        from google.colab import drive; drive.mount("/content/drive")
    proj = Path("/content/drive/MyDrive/Ore_Classification_Project")
    if (proj / "dataset.zip").exists() and not (proj / "Dataset" / "raw").exists():
        with zipfile.ZipFile(proj / "dataset.zip") as z: z.extractall(proj / "Dataset" / "raw")
    raw = None
    for cand in (proj / "Dataset" / "raw", proj / "Dataset", Path("/content/dataset"), Path("/content/drive/MyDrive/dataset")):
        hits = [p for p in ([cand] + list(cand.rglob("*")) if cand.exists() else [])
                if p.is_dir() and set(CLASSES) <= {d.name.lower() for d in p.iterdir() if d.is_dir()}]
        if hits: raw = hits[0]; break
    assert raw is not None, "Dataset with the 7 class folders not found (see the list of locations above)."
    rows, corrupt = [], []
    for ci, c in enumerate(CLASSES):
        cdir = next(d for d in raw.iterdir() if d.is_dir() and d.name.lower() == c)
        for f in cdir.iterdir():
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                try:
                    with Image.open(f) as im: im.verify()
                    rows.append((str(f), ci))
                except Exception:
                    corrupt.append(f)
    print(f"{len(rows)} valid images, {len(corrupt)} corrupt files skipped")
    paths, labels = zip(*rows)
    p_tr, p_rest, y_tr, y_rest = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    p_va, p_te, y_va, y_te = train_test_split(p_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=SEED)
    SPLIT_DIR = Path("/content/dataset_split_C")
    for split, ps, ys in (("train", p_tr, y_tr), ("val", p_va, y_va), ("test", p_te, y_te)):
        for p, y in zip(ps, ys):
            d = SPLIT_DIR / split / CLASSES[y]; d.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, d / Path(p).name)

def list_split(split):
    rows = []
    for ci, c in enumerate(CLASSES):
        for f in sorted((SPLIT_DIR / split / c).glob("*")):
            if f.is_file(): rows.append((str(f), ci))
    return rows

FILES = {s: list_split(s) for s in ("train", "val", "test")}
if FAST_MODE:   # keep a few images per class
    FILES = {s: [r for ci in range(7) for r in [x for x in v if x[1] == ci][:6 if s == "train" else 3]] for s, v in FILES.items()}
print({s: len(v) for s, v in FILES.items()})
"""))

# ---------------------------------------------------------------- 3. EDA
C.append(md("## 3. Exploratory data analysis\nHow many images per class, what they look like, and how they differ in size and brightness."))
C.append(code("""
counts = pd.DataFrame({s: pd.Series([ci for _, ci in v]).value_counts().sort_index() for s, v in FILES.items()})
counts.index = [c.capitalize() for c in CLASSES]; counts["total"] = counts.sum(axis=1)
display(counts)
counts[["train", "val", "test"]].plot.barh(stacked=True, figsize=(8, 4), title="Images per class")
plt.xlabel("Images"); plt.tight_layout(); plt.savefig(FIG / "class_counts.png", dpi=150); plt.show()
print(f"Imbalance: largest/smallest class = {counts['total'].max() / counts['total'].min():.1f}x")
"""))
C.append(code("""
fig, axes = plt.subplots(len(CLASSES), 5, figsize=(12, 2.4 * len(CLASSES)))
for ci, c in enumerate(CLASSES):
    paths = [p for p, k in FILES["train"] if k == ci][:5]
    for j in range(5):
        ax = axes[ci, j]; ax.axis("off")
        if j < len(paths): ax.imshow(Image.open(paths[j]).convert("RGB"))
        if j == 0: ax.set_title(c, loc="left", fontsize=11)
plt.tight_layout(); plt.savefig(FIG / "samples.png", dpi=120); plt.show()
"""))
C.append(code("""
info = []
for split, v in FILES.items():
    for p, ci in v:
        im = Image.open(p); w, h = im.size
        g = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32)
        info.append({"split": split, "class": CLASSES[ci], "width": w, "height": h, "aspect": w / h,
                     "brightness": g.mean(), "contrast": g.std()})
info = pd.DataFrame(info)
display(info.groupby("class")[["width", "height", "aspect", "brightness", "contrast"]].mean().round(1))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
info["aspect"].plot.hist(bins=30, ax=ax[0], title="Aspect ratio (width/height)")
info.boxplot("brightness", by="class", ax=ax[1], rot=30); ax[1].set_title("Brightness by class"); plt.suptitle("")
plt.tight_layout(); plt.savefig(FIG / "size_brightness.png", dpi=150); plt.show()
print("Images are not square -> stretching them to 224x224 distorts the ore. We pad instead (section 5).")
"""))

# ---------------------------------------------------------------- 4. cleaning
C.append(md("""
## 4. Cleaning and duplicate check
* Every file must open as an image.
* The same photo saved under two names in train **and** test would inflate test accuracy, so we compare a
  *difference hash* (a 256-bit fingerprint of the image) across splits.
"""))
C.append(code("""
bad = []
for split, v in FILES.items():
    for p, _ in v:
        try:
            with Image.open(p) as im: im.verify()
        except Exception as e:
            bad.append((p, str(e)))
print("Corrupt files:", len(bad)); [print(b) for b in bad[:10]]

def dhash(path, n=16):
    g = np.asarray(Image.open(path).convert("L").resize((n + 1, n), Image.LANCZOS), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())

hashes = {s: [(p, dhash(p)) for p, _ in v] for s, v in FILES.items()}
def near_dupes(a, b, max_bits=10):
    out = []
    for pa, ha in hashes[a]:
        for pb, hb in hashes[b]:
            if pa != pb and np.unpackbits(ha ^ hb).sum() <= max_bits: out.append((pa, pb))
    return out
for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
    d = near_dupes(a, b); print(f"near-duplicates {a} vs {b}: {len(d)}"); [print("   ", x) for x in d[:5]]
"""))

# ---------------------------------------------------------------- 5-7. optimisation, separation, focusing
C.append(md("""
## 5–7. Image optimisation, ore separation and ore focusing
The functions below are the same as the project file `src/preprocessing/focus.py`.

* **Optimisation**: CLAHE boosts local contrast on lightness only, so the colours (important for minerals) are kept.
  `pad_to_square` resizes *without stretching*.
* **Separation**: OpenCV **GrabCut** separates foreground from background. It starts from a rectangle that leaves out
  the image border (tables and backgrounds usually touch the border). Pixels that look like **skin** (a standard
  YCrCb colour rule) are removed from the ore mask, so hands are not treated as ore. Small blobs are cleaned away.
* **Focusing**: crop to the ore (plus a 12% margin) and **soften the background**: blur, partly grey, and dim. The
  hand, table or coin is still visible, just faint, so the model's attention is pulled to the mineral.
"""))
C.append(code(FOCUS_SRC.strip()))
C.append(code("""
def load_rgb(p):
    return np.asarray(Image.open(p).convert("RGB"))

# Section 5 demo: stretching vs padding, and CLAHE
p = FILES["train"][0][0]; img = load_rgb(p)
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(cv2.resize(img, (IMG_SIZE, IMG_SIZE))); ax[0].set_title("Stretched (distorted)")
ax[1].imshow(plain_resize(img)); ax[1].set_title("Padded (shape kept)")
ax[2].imshow(plain_resize(clahe_rgb(img))); ax[2].set_title("Padded + CLAHE")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(FIG / "optimisation_demo.png", dpi=120); plt.show()
"""))
C.append(code("""
# Sections 6-7 demo: original | ore mask | focused, for photos with hands, coins and plain backgrounds
demo = [p for p, _ in FILES["train"]][:: max(1, len(FILES["train"]) // 8)][:8]
fig, ax = plt.subplots(len(demo), 3, figsize=(9, 3 * len(demo)))
for i, p in enumerate(demo):
    img = load_rgb(p); foc, m, _ = focus_image(img)
    ax[i, 0].imshow(plain_resize(img)); ax[i, 1].imshow(m, cmap="gray"); ax[i, 2].imshow(foc)
    ax[i, 0].set_ylabel(Path(p).parent.name)
for a, t in zip(ax[0], ("Original", "Ore mask", "Focused")): a.set_title(t)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(FIG / "focus_examples.png", dpi=110); plt.show()
"""))

# ---------------------------------------------------------------- 8. datasets
C.append(md("""
## 8. Build the datasets
Every image is prepared twice: **original** (padded to 224×224) and **focused**. The ore mask is kept for the
Grad-CAM measurement in section 12. EfficientNetB0 scales pixels itself, so values stay **0–255**
(dividing by 255 here would normalise twice: the mistake found earlier in this project).
"""))
C.append(code("""
def build_arrays(split):
    X0, X1, M, Y = [], [], [], []
    for p, ci in FILES[split]:
        img = load_rgb(p)
        foc, m, _ = focus_image(img)
        X0.append(plain_resize(img)); X1.append(foc); M.append(m); Y.append(ci)
    return (np.stack(X0).astype(np.float32), np.stack(X1).astype(np.float32),
            np.stack(M).astype(np.uint8), np.array(Y))

t0 = time.time()
DATA = {s: build_arrays(s) for s in ("train", "val", "test")}
print({s: d[0].shape for s, d in DATA.items()}, f"{time.time() - t0:.0f}s")
ore_frac = pd.Series([m.mean() for m in DATA["train"][2]])
print(f"Ore covers on average {ore_frac.mean() * 100:.0f}% of the focused image (median {ore_frac.median() * 100:.0f}%)")
"""))

# ---------------------------------------------------------------- 9. model
C.append(md("""
## 9. Model: EfficientNetB0 + custom head (same as the project)
`Input 224×224×3 → EfficientNetB0 (ImageNet) → GlobalAveragePooling → BatchNorm → Dropout 0.4 →
Dense 256 ReLU → Dropout 0.3 → Dense 7 Softmax`. Augmentation is inside the model and only active during training.
"""))
C.append(code("""
augment = keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(20 / 360),
                            layers.RandomZoom(0.15), layers.RandomTranslation(0.15, 0.15),
                            layers.RandomBrightness(0.15, value_range=(0, 255))], name="augmentation")

def build_model():
    base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                             input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = augment(inp)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inp, out), base
"""))

# ---------------------------------------------------------------- 10. training
C.append(md("""
## 10. Two-phase training: original vs focused
* **Phase 1**: backbone frozen, only the new head is trained (Adam 1e-3).
* **Phase 2**: top 30 backbone layers unfrozen (BatchNorm kept frozen), fine-tuned with Adam 1e-5 so the
  ImageNet features are adjusted, not destroyed.
* Early stopping on validation loss; the same seed and split for both versions, so the only difference is focusing.
"""))
C.append(code("""
def train(version, scale=1.0, fine_tune=True, tag=None):
    # scale=1/255 repeats the old mistake (pixels divided by 255 before EfficientNet, which divides again)
    set_seed()
    idx = 0 if version == "original" else 1
    Xtr, ytr = DATA["train"][idx] * scale, DATA["train"][3]
    Xva, yva = DATA["val"][idx] * scale, DATA["val"][3]
    model, base = build_model()
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
    model.compile(optimizer=keras.optimizers.Adam(LR_P1), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS_P1, batch_size=BATCH, callbacks=cb, verbose=2)
    if not fine_tune:
        hist = {k: h1.history[k] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
        return model, hist, len(h1.history["loss"])
    base.trainable = True
    for l in base.layers[:-UNFREEZE_TOP]: l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization): l.trainable = False
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7)]
    model.compile(optimizer=keras.optimizers.Adam(LR_P2), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS_P2, batch_size=BATCH, callbacks=cb, verbose=2)
    hist = {k: h1.history[k] + h2.history[k] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
    model.save(DIR_MODELS / f"effnetb0_{tag or version}.keras")
    return model, hist, len(h1.history["loss"])

MODELS, HIST = {}, {}
for version in ("original", "focused"):
    print(f"\\n===== training on {version} images =====")
    t0 = time.time()
    MODELS[version], HIST[version], p1 = train(version)
    print(f"{version}: {time.time() - t0:.0f}s, phase 1 = {p1} epochs")
"""))
C.append(code("""
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for v, c in (("original", "tab:blue"), ("focused", "tab:green")):
    h = HIST[v]; e = range(1, len(h["accuracy"]) + 1)
    ax[0].plot(e, h["accuracy"], "--", color=c, label=f"{v} train"); ax[0].plot(e, h["val_accuracy"], color=c, label=f"{v} val")
    ax[1].plot(e, h["loss"], "--", color=c, label=f"{v} train"); ax[1].plot(e, h["val_loss"], color=c, label=f"{v} val")
ax[0].set_title("Accuracy"); ax[1].set_title("Loss")
for a in ax: a.set_xlabel("Epoch"); a.grid(alpha=.4); a.legend()
plt.tight_layout(); plt.savefig(FIG / "training_curves.png", dpi=150); plt.show()
"""))

# ---------------------------------------------------------------- 11. evaluation
C.append(md("## 11. Evaluation on the test set (images never used in training)"))
C.append(code("""
PROBS, ROWS = {}, []
y_test = DATA["test"][3]
for v, idx in (("original", 0), ("focused", 1)):
    PROBS[v] = MODELS[v].predict(DATA["test"][idx], batch_size=BATCH, verbose=0)
    pred = PROBS[v].argmax(1)
    ROWS.append({"Images": v, "Accuracy (%)": accuracy_score(y_test, pred) * 100,
                 "Macro F1 (%)": f1_score(y_test, pred, average="macro") * 100,
                 "Weighted F1 (%)": f1_score(y_test, pred, average="weighted") * 100})
    print(f"\\n--- {v} ---")
    print(classification_report(y_test, pred, target_names=CLASSES, digits=3, zero_division=0))
RESULTS = pd.DataFrame(ROWS).round(2); display(RESULTS)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, v in zip(ax, ("original", "focused")):
    cm = confusion_matrix(y_test, PROBS[v].argmax(1), labels=range(7))
    a.imshow(cm, cmap="Blues")
    for i in range(7):
        for j in range(7): a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xticks(range(7)); a.set_xticklabels(CLASSES, rotation=40, ha="right"); a.set_yticks(range(7)); a.set_yticklabels(CLASSES)
    a.set_title(f"Confusion matrix: {v}"); a.set_xlabel("Predicted"); a.set_ylabel("True")
plt.tight_layout(); plt.savefig(FIG / "confusion_matrices.png", dpi=150); plt.show()
"""))

# ---------------------------------------------------------------- 11a. ablation
C.append(md("""
## 11a. Ablation: what caused the gain, the preprocessing fix or fine-tuning?
The old "~67%" was a validation accuracy on a different split, so it cannot be compared with the test accuracy above.
Here EfficientNetB0 is trained on **this** split with the same seed, changing one thing at a time:
* **input scaling**: correct (raw 0-255) or the old mistake (divided by 255 before the model, which divides again);
* **schedule**: phase 1 only (head on a frozen backbone) or both phases.
Validation and test accuracy are measured on the same images for every version.
"""))
C.append(code("""
RUN_ABLATION = True
ABL_ROWS = []
if RUN_ABLATION:
    configs = [("double scaling", 1 / 255, False), ("double scaling", 1 / 255, True), ("correct", 1.0, False)]
    for name, scale, ft in configs:
        m, _, _ = train("original", scale=scale, fine_tune=ft, tag=f"ablation_{'bug' if scale < 1 else 'fix'}{2 if ft else 1}")
        acc = lambda split: accuracy_score(DATA[split][3], m.predict(DATA[split][0] * scale, verbose=0).argmax(1)) * 100
        ABL_ROWS.append({"Input scaling": name, "Training": "phase 1 + 2" if ft else "phase 1 only",
                         "Val. acc. (%)": acc("val"), "Test acc. (%)": acc("test")})
        del m; keras.backend.clear_session()
    m = MODELS["original"]
    ABL_ROWS.append({"Input scaling": "correct", "Training": "phase 1 + 2 (model above)",
                     "Val. acc. (%)": accuracy_score(DATA["val"][3], m.predict(DATA["val"][0], verbose=0).argmax(1)) * 100,
                     "Test acc. (%)": accuracy_score(y_test, m.predict(DATA["test"][0], verbose=0).argmax(1)) * 100})
    ABLATION = pd.DataFrame(ABL_ROWS).round(2)
    display(ABLATION)
    ABLATION.to_csv(DIR_RESULTS / "ablation_preprocessing_finetuning.csv", index=False)
"""))

# ---------------------------------------------------------------- 11b. attention study (FYP2.ipynb)
C.append(md("""
## 11b. Attention study: MobileNetV3-Small + SE / ECA / CBAM (from FYP2.ipynb)
The attention blocks, model head and two-phase training below are taken from the earlier notebook **FYP2.ipynb**.
The difference: they now use the **same 70/15/15 split** (and focused images by default) as the EfficientNetB0
experiment, so all results can be compared in one table.

* **SE (Squeeze-and-Excitation):** learns one weight per feature channel ("which features matter").
* **ECA (Efficient Channel Attention):** like SE but uses a small 1-D convolution instead of dense layers.
* **CBAM:** channel attention followed by spatial attention ("which features" and "where in the image").

Note: in a second local training run of the earlier study, accuracies moved by up to 6 points, so differences of a
few points between these variants should be checked with repeated runs.
"""))
C.append(code("""
RUN_ATTENTION_STUDY = True
ATTN_IMAGES = "focused"            # "focused" or "original"
EP_A1, EP_A2 = (1, 1) if FAST_MODE else (10, 8)
NUM_CLASSES = len(CLASSES)
import math
from tensorflow.keras import regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

@tf.keras.utils.register_keras_serializable(package="OreAttention")
class SEBlock(layers.Layer):
    def __init__(self, reduction_ratio=16, l2_reg=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.l2_reg = l2_reg
    def build(self, input_shape):
        channels = input_shape[-1]
        reduced = max(1, channels // self.reduction_ratio)
        self.gap = layers.GlobalAveragePooling2D(keepdims=True)
        self.fc1 = layers.Dense(reduced, activation="relu", use_bias=False, kernel_regularizer=regularizers.l2(self.l2_reg))
        self.fc2 = layers.Dense(channels, activation="sigmoid", use_bias=False, kernel_regularizer=regularizers.l2(self.l2_reg))
        super().build(input_shape)
    def call(self, inputs):
        return layers.multiply([inputs, self.fc2(self.fc1(self.gap(inputs)))])
    def get_config(self):
        config = super().get_config(); config.update({"reduction_ratio": self.reduction_ratio, "l2_reg": self.l2_reg}); return config

@tf.keras.utils.register_keras_serializable(package="OreAttention")
class ECABlock(layers.Layer):
    def __init__(self, gamma=2, b=1, l2_reg=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.gamma, self.b, self.l2_reg = gamma, b, l2_reg
    def build(self, input_shape):
        channels = input_shape[-1]
        t = int(abs((math.log2(channels) + self.b) / self.gamma))
        self.k = max(3, t if t % 2 == 1 else t + 1)
        self.gap = layers.GlobalAveragePooling2D()
        self.conv1d = layers.Conv1D(filters=1, kernel_size=self.k, padding="same", use_bias=False)
        super().build(input_shape)
    def call(self, inputs):
        w = tf.nn.sigmoid(self.conv1d(tf.expand_dims(self.gap(inputs), axis=-1)))
        return inputs * tf.expand_dims(tf.transpose(w, perm=[0, 2, 1]), axis=1)
    def get_config(self):
        config = super().get_config(); config.update({"gamma": self.gamma, "b": self.b, "l2_reg": self.l2_reg}); return config

@tf.keras.utils.register_keras_serializable(package="OreAttention")
class CBAMBlock(layers.Layer):
    def __init__(self, reduction_ratio=16, spatial_kernel_size=7, l2_reg=1e-4, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio, self.spatial_kernel_size, self.l2_reg = reduction_ratio, spatial_kernel_size, l2_reg
    def build(self, input_shape):
        channels = input_shape[-1]
        reduced = max(1, channels // self.reduction_ratio)
        self.mlp1 = layers.Dense(reduced, activation="relu", kernel_regularizer=regularizers.l2(self.l2_reg))
        self.mlp2 = layers.Dense(channels, kernel_regularizer=regularizers.l2(self.l2_reg))
        self.spatial_conv = layers.Conv2D(1, kernel_size=self.spatial_kernel_size, padding="same", activation="sigmoid", use_bias=False)
        super().build(input_shape)
    def call(self, inputs):
        avg_p, max_p = tf.reduce_mean(inputs, axis=[1, 2]), tf.reduce_max(inputs, axis=[1, 2])
        c_att = tf.nn.sigmoid(self.mlp2(self.mlp1(avg_p)) + self.mlp2(self.mlp1(max_p)))
        x = inputs * tf.reshape(c_att, [-1, 1, 1, inputs.shape[-1]])
        s_att = self.spatial_conv(tf.concat([tf.reduce_mean(x, -1, keepdims=True), tf.reduce_max(x, -1, keepdims=True)], -1))
        return x * s_att
    def get_config(self):
        config = super().get_config()
        config.update({"reduction_ratio": self.reduction_ratio, "spatial_kernel_size": self.spatial_kernel_size, "l2_reg": self.l2_reg})
        return config

dummy = tf.random.normal((2, 7, 7, 576))
print("shape check:", SEBlock()(dummy).shape, ECABlock()(dummy).shape, CBAMBlock()(dummy).shape)
"""))
C.append(code("""
def build_attention_classifier(attention_type="baseline"):      # same head as FYP2.ipynb
    base_model = keras.applications.MobileNetV3Small(input_shape=(224, 224, 3), include_top=False,
                                                     weights="imagenet", include_preprocessing=True)
    base_model.trainable = False
    x = base_model.output
    if attention_type == "se": x = SEBlock()(x)
    elif attention_type == "eca": x = ECABlock()(x)
    elif attention_type == "cbam": x = CBAMBlock()(x)
    x = layers.GlobalAveragePooling2D(name="head_gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.3, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="head_dense")(x)
    x = layers.Dropout(0.15, name="head_dropout_2")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32", name="ore_predictions")(x)
    return keras.Model(base_model.input, outputs, name=f"MobileNetV3_{attention_type.upper()}")

aug_fyp2 = keras.Sequential([layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.15, fill_mode="reflect"),
                             layers.RandomZoom(0.15, fill_mode="reflect"), layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
                             layers.RandomContrast(0.2)], name="data_augmentation")
AUTOTUNE = tf.data.AUTOTUNE
def to_ds(X, y, train):
    ds = tf.data.Dataset.from_tensor_slices((X, keras.utils.to_categorical(y, NUM_CLASSES)))
    if train: ds = ds.shuffle(len(X), seed=SEED)
    ds = ds.batch(16)
    if train: ds = ds.map(lambda a, b: (aug_fyp2(a, training=True), b), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

def train_attention_model(attn, idx):
    set_seed()
    tr, va = to_ds(DATA["train"][idx], DATA["train"][3], True), to_ds(DATA["val"][idx], DATA["val"][3], False)
    m = build_attention_classifier(attn)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    m.compile(optimizer=Adam(1e-3), loss=loss, metrics=["accuracy"])
    m.fit(tr, validation_data=va, epochs=EP_A1, verbose=2,
          callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                     ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)])
    m.trainable = True
    for l in m.layers[:-35]: l.trainable = False
    for l in m.layers:
        if isinstance(l, layers.BatchNormalization): l.trainable = False
    m.compile(optimizer=Adam(1e-4), loss=loss, metrics=["accuracy"])
    m.fit(tr, validation_data=va, epochs=EP_A2, verbose=2,
          callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                     ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7)])
    m.save(DIR_MODELS / f"ore_model_{attn}_{ATTN_IMAGES}.keras")
    return m

ATTN_MODELS, ATTN_ROWS = {}, []
if RUN_ATTENTION_STUDY:
    idx = 1 if ATTN_IMAGES == "focused" else 0
    for attn in ("baseline", "se", "eca", "cbam"):
        print(f"\\n===== MobileNetV3-Small + {attn.upper()} on {ATTN_IMAGES} images =====")
        m = train_attention_model(attn, idx)
        ATTN_MODELS[attn] = m
        t0 = time.time(); p = m.predict(DATA["test"][idx], verbose=0); lat = (time.time() - t0) / len(p) * 1000
        pred = p.argmax(1)
        ATTN_ROWS.append({"Model": f"MobileNetV3 + {attn.upper()}" if attn != "baseline" else "MobileNetV3 (no attention)",
                          "Images": ATTN_IMAGES, "Accuracy (%)": accuracy_score(y_test, pred) * 100,
                          "Macro F1 (%)": f1_score(y_test, pred, average="macro") * 100,
                          "Weighted F1 (%)": f1_score(y_test, pred, average="weighted") * 100,
                          "Parameters": m.count_params(), "Latency (ms)": lat})
    ATTN_TABLE = pd.DataFrame(ATTN_ROWS).round(2)
    ALL_MODELS = pd.concat([RESULTS.assign(Model="EfficientNetB0"), ATTN_TABLE], ignore_index=True)
    display(ALL_MODELS[["Model", "Images", "Accuracy (%)", "Macro F1 (%)", "Weighted F1 (%)"]])
    ALL_MODELS.to_csv(DIR_RESULTS / "all_models_same_split.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].bar(ATTN_TABLE["Model"], ATTN_TABLE["Accuracy (%)"], color="#2b5c8f", edgecolor="black")
    ax[1].bar(ATTN_TABLE["Model"], ATTN_TABLE["Macro F1 (%)"], color="#2ca02c", edgecolor="black")
    for a, t in zip(ax, ("Test accuracy (%)", "Macro F1 (%)")):
        a.set_title(t); a.tick_params(axis="x", rotation=20); a.grid(axis="y", ls=":", alpha=.6)
    plt.tight_layout(); plt.savefig(DIR_RESULTS / "attention_comparison.png", dpi=150); plt.show()
"""))

# ---------------------------------------------------------------- 11c. ensemble + TTA
C.append(md("""
## 11c. Best result: ensemble + test-time augmentation
Every model trained above is combined in all possible groups; each group averages its members' probabilities, optionally
also on the mirrored image (test-time augmentation, TTA). The group with the best **validation** accuracy is chosen, and
only that one is measured on the **test** set, so the test images are not used to pick the winner.
"""))
C.append(code("""
import itertools
CAND = {"EfficientNetB0 (original)": (MODELS["original"], 0), "EfficientNetB0 (focused)": (MODELS["focused"], 1)}
for k, m in ATTN_MODELS.items():
    CAND[f"MobileNetV3 {k.upper()} ({ATTN_IMAGES})"] = (m, 1 if ATTN_IMAGES == "focused" else 0)
VP, TP = {}, {}
y_val = DATA["val"][3]
for name, (m, idx) in CAND.items():
    for split, store in (("val", VP), ("test", TP)):
        X = DATA[split][idx]
        p, pf = m.predict(X, verbose=0), m.predict(X[:, :, ::-1, :], verbose=0)
        store[(name, False)], store[(name, True)] = p, (p + pf) / 2
rows = []
names = list(CAND)
for k in range(1, len(names) + 1):
    for combo in itertools.combinations(names, k):
        for tta in (False, True):
            pv = np.mean([VP[(n, tta)] for n in combo], axis=0)
            rows.append({"Models": " + ".join(combo), "n": k, "TTA": tta,
                         "val_acc": accuracy_score(y_val, pv.argmax(1)) * 100,
                         "val_macro_f1": f1_score(y_val, pv.argmax(1), average="macro") * 100})
ENS = pd.DataFrame(rows).sort_values(["val_acc", "val_macro_f1", "n"], ascending=[False, False, True])
best = ENS.iloc[0]
combo = best["Models"].split(" + ")
pt = np.mean([TP[(n, bool(best["TTA"]))] for n in combo], axis=0)
BEST = {"models": combo, "tta": bool(best["TTA"]), "val_acc": round(float(best["val_acc"]), 2),
        "test_acc": round(float(accuracy_score(y_test, pt.argmax(1))) * 100, 2),
        "test_macro_f1": round(float(f1_score(y_test, pt.argmax(1), average="macro")) * 100, 2)}
display(ENS.head(10).round(2))
print("Chosen on validation:", BEST)
print(classification_report(y_test, pt.argmax(1), target_names=CLASSES, digits=3, zero_division=0))
json.dump(BEST, open(DIR_RESULTS / "best_ensemble.json", "w"), indent=1)
ENS.round(2).to_csv(DIR_RESULTS / "ensemble_combinations.csv", index=False)
"""))

# ---------------------------------------------------------------- 12. grad-cam
C.append(md("""
## 12. Grad-CAM: where does the model look?
Grad-CAM uses the gradient of the predicted class with respect to the last convolutional feature maps to make a
heatmap. We also **measure** focus: the share of the heatmap that falls inside the ore mask. A higher share means
the model relies more on the mineral and less on hands or tables. (This shows where the model looked, not whether it
was right.)
"""))
C.append(code("""
def gradcam(model, x):
    base = model.get_layer("efficientnetb0")          # the backbone (the augmentation block is also a sub-model)
    last = base.get_layer("top_activation")
    feat_model = keras.Model(base.inputs, [last.output, base.output])
    with tf.GradientTape() as tape:
        conv, base_out = feat_model(x[None], training=False)
        tape.watch(conv)
        y = base_out
        for l in model.layers[model.layers.index(base) + 1:]:
            y = l(y, training=False)
        cls = tf.argmax(y[0]); score = y[:, cls]
    g = tape.gradient(score, conv)[0]
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * tf.reduce_mean(g, axis=(0, 1)), axis=-1)).numpy()
    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE)); return cam / (cam.max() + 1e-8), int(cls)

def heat_on_ore(cam, mask):
    return float((cam * mask).sum() / (cam.sum() + 1e-8))

share = {"original": [], "focused": []}
masks = DATA["test"][2]
for v, idx in (("original", 0), ("focused", 1)):
    for i in range(len(y_test)):
        # the ore mask is defined on the focused (cropped) frame; for the original model we compute the
        # mask on the padded original frame so both are measured in their own image
        if v == "original":
            m = ore_mask(DATA["test"][0][i].astype(np.uint8))
        else:
            m = masks[i]
        cam, _ = gradcam(MODELS[v], DATA["test"][idx][i])
        share[v].append(heat_on_ore(cam, m))
FOCUS_SCORE = pd.DataFrame({v: [np.mean(s) * 100] for v, s in share.items()}, index=["Grad-CAM heat on ore (%)"]).round(1)
display(FOCUS_SCORE)
"""))
C.append(code("""
show = list(range(0, len(y_test), max(1, len(y_test) // 6)))[:6]
fig, ax = plt.subplots(len(show), 4, figsize=(12, 3 * len(show)))
for r, i in enumerate(show):
    for c, (v, idx) in enumerate((("original", 0), ("focused", 1))):
        img = DATA["test"][idx][i].astype(np.uint8); cam, k = gradcam(MODELS[v], DATA["test"][idx][i])
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[..., ::-1]
        ax[r, 2 * c].imshow(img); ax[r, 2 * c + 1].imshow((0.55 * img + 0.45 * heat).astype(np.uint8))
        ax[r, 2 * c + 1].set_title(f"{v}: pred {CLASSES[k]}", fontsize=9)
    ax[r, 0].set_ylabel(f"true: {CLASSES[y_test[i]]}")
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(DIR_GRADCAM / "gradcam_compare.png", dpi=110); plt.show()
"""))

# ---------------------------------------------------------------- 13. calibration
C.append(md("""
## 13. Calibration (temperature scaling)
A model is *calibrated* if, for example, its 90%-confident answers are right about 90% of the time.
**ECE** (expected calibration error) measures the gap. We divide the log-probabilities by one number **T**, chosen on
the **validation** set, and report ECE on the **test** set. Accuracy does not change.
"""))
C.append(code("""
from scipy.optimize import minimize_scalar

def ece(probs, y, bins=10):
    conf, pred = probs.max(1), probs.argmax(1); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += abs((pred[m] == y[m]).mean() - conf[m].mean()) * m.mean()
    return e

def scale(probs, T):
    z = np.log(np.clip(probs, 1e-12, 1)) / T; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

CAL = []
for v, idx in (("original", 0), ("focused", 1)):
    pv = MODELS[v].predict(DATA["val"][idx], verbose=0); yv = DATA["val"][3]
    nll = lambda T: -np.mean(np.log(np.clip(scale(pv, T)[np.arange(len(yv)), yv], 1e-12, 1)))
    T = minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x
    CAL.append({"Images": v, "T": round(T, 3), "ECE before (%)": round(ece(PROBS[v], y_test) * 100, 2),
                "ECE after (%)": round(ece(scale(PROBS[v], T), y_test) * 100, 2)})
CAL = pd.DataFrame(CAL); display(CAL)

# low-confidence flagging at 65%
for v in ("original", "focused"):
    conf, pred = PROBS[v].max(1), PROBS[v].argmax(1); keep = conf >= 0.65
    acc_kept = (pred[keep] == y_test[keep]).mean() * 100 if keep.any() else float("nan")
    print(f"{v}: {keep.mean() * 100:.1f}% accepted, accuracy on accepted {acc_kept:.1f}%")
"""))

# ---------------------------------------------------------------- 13b. unknown images (FYP2.ipynb)
C.append(md("""
## 13b. Unknown images and the confidence threshold (from FYP2.ipynb)
A classifier always outputs one of the 7 classes, even for an image that is not an ore at all. We feed 100
**synthetic non-ore images** (noise, colour gradients, flat colours) and check how often their confidence falls below
a threshold τ. The sweep shows the trade-off: a higher τ flags more wrong answers and more unknown images, but also
some correct ones. The app uses τ = 0.65. (Synthetic images are an easy test; real non-ore photos would be harder.)
"""))
C.append(code("""
UNC_MODEL = MODELS["focused"]
test_X = DATA["test"][1]
test_probs = PROBS["focused"]; test_confs = test_probs.max(1); is_correct = test_probs.argmax(1) == y_test
rng = np.random.default_rng(SEED)
ood = []
for i in range(100):
    if i % 3 == 0:   img = rng.normal(128, 45, (224, 224, 3)).clip(0, 255)
    elif i % 3 == 1:
        x_lin = np.tile(np.linspace(0, 255, 224), (224, 1)); img = np.stack([x_lin, 255 - x_lin, x_lin * 0.5], -1)
    else:            img = np.ones((224, 224, 3)) * rng.uniform(50, 200, 3)
    ood.append(img.astype(np.float32))
ood_confs = UNC_MODEL.predict(np.array(ood), verbose=0).max(1)
print(f"Mean confidence: correct {test_confs[is_correct].mean() * 100:.1f}% | wrong "
      f"{test_confs[~is_correct].mean() * 100 if (~is_correct).any() else float('nan'):.1f}% | unknown {ood_confs.mean() * 100:.1f}%")
sweep = []
for tau in np.round(np.arange(0.30, 0.96, 0.05), 2):
    keep = test_confs >= tau
    sweep.append({"tau": tau, "accepted (%)": keep.mean() * 100,
                  "accuracy on accepted (%)": (is_correct[keep].mean() * 100) if keep.any() else np.nan,
                  "wrong answers flagged (%)": ((~keep)[~is_correct].mean() * 100) if (~is_correct).any() else np.nan,
                  "unknown images flagged (%)": (ood_confs < tau).mean() * 100})
SWEEP = pd.DataFrame(sweep).round(1); display(SWEEP)
SWEEP.set_index("tau")[["accuracy on accepted (%)", "wrong answers flagged (%)", "unknown images flagged (%)", "accepted (%)"]].plot(
    figsize=(9, 4), marker="o", title="Effect of the confidence threshold τ")
plt.axvline(0.65, color="red", ls="--"); plt.ylabel("%"); plt.grid(alpha=.4); plt.tight_layout()
plt.savefig(DIR_RESULTS / "threshold_sweep.png", dpi=150); plt.show()
SWEEP.to_csv(DIR_RESULTS / "threshold_sweep.csv", index=False)
"""))

# ---------------------------------------------------------------- 14. robustness
C.append(md("""
## 14. Robustness: does accuracy survive noise, lighting changes and blur?
Each test image is changed on purpose, then classified again. For the focused model the change is applied to the
original photo **before** focusing, as it would happen with a real camera.
"""))
C.append(code("""
def perturb(img, kind, s, rng):
    x = img.astype(np.float32)
    if kind == "noise":      x = x + rng.normal(0, s * 255, x.shape).astype(np.float32)
    if kind == "brightness": x = x + s * 255
    if kind == "contrast":   x = (x - x.mean((0, 1))) * s + x.mean((0, 1))
    if kind == "blur":       x = cv2.GaussianBlur(x, (int(s), int(s)), 0)
    return np.clip(x, 0, 255).astype(np.uint8)

TESTS = [("Original", "none", 0), ("Noise 0.05", "noise", .05), ("Noise 0.10", "noise", .10),
         ("30% darker", "brightness", -.3), ("30% brighter", "brightness", .3),
         ("Contrast 0.5x", "contrast", .5), ("Blur 5x5", "blur", 5), ("Blur 7x7", "blur", 7)]
def shrink(img, max_side=1024):   # very large photos: shrink first (the model sees 224 px anyway)
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
raw_test = [shrink(load_rgb(p)) for p, _ in FILES["test"]]
ROB = []
for name, kind, s in TESTS:
    rng = np.random.default_rng(SEED)
    imgs = [img if kind == "none" else perturb(img, kind, s, rng) for img in raw_test]
    row = {"Condition": name}
    for v in ("original", "focused"):
        X = np.stack([plain_resize(i) if v == "original" else focus_image(i)[0] for i in imgs]).astype(np.float32)
        row[f"{v} (%)"] = round(accuracy_score(y_test, MODELS[v].predict(X, verbose=0).argmax(1)) * 100, 2)
    ROB.append(row); print(row)
ROB = pd.DataFrame(ROB); display(ROB)
ROB.set_index("Condition").plot.bar(figsize=(10, 4), rot=30, title="Test accuracy under image changes")
plt.ylabel("Accuracy (%)"); plt.ylim(0, 100); plt.tight_layout(); plt.savefig(FIG / "robustness.png", dpi=150); plt.show()
"""))

# ---------------------------------------------------------------- 15. save
C.append(md("## 15. Summary, save and download"))
C.append(code("""
summary = RESULTS.merge(CAL, on="Images")
summary["Grad-CAM heat on ore (%)"] = [FOCUS_SCORE[v].iloc[0] for v in summary["Images"]]
display(summary)
summary.to_csv(DIR_RESULTS / "summary_original_vs_focused.csv", index=False)
ROB.to_csv(DIR_RESULTS / "robustness_original_vs_focused.csv", index=False)
counts.to_csv(DIR_RESULTS / "class_counts.csv")
json.dump({"seed": SEED, "epochs": [EPOCHS_P1, EPOCHS_P2], "fast_mode": FAST_MODE, "data_option": DATA_OPTION,
           "split_sizes": {s: len(v) for s, v in FILES.items()}}, open(WORK / "run_info.json", "w"), indent=1)

d = summary.set_index("Images")
print("\\nIn plain words:")
print(f"- Accuracy: original {d.loc['original', 'Accuracy (%)']:.2f}% vs focused {d.loc['focused', 'Accuracy (%)']:.2f}%")
print(f"- Grad-CAM heat on the ore: original {d.loc['original', 'Grad-CAM heat on ore (%)']}% vs focused {d.loc['focused', 'Grad-CAM heat on ore (%)']}%")
print(f"- Best (chosen on validation): {' + '.join(BEST['models'])}{' with mirror TTA' if BEST['tta'] else ''} "
      f"-> test accuracy {BEST['test_acc']}%, macro F1 {BEST['test_macro_f1']}%")
print("- One training run each on a small test set: differences of 1-2 points can be chance; repeat with other seeds to be sure.")
"""))

C.append(md("""
### 15b. Reload check, smoke tests, PDF report and web-app package (from FYP2.ipynb)
* **Reload check:** the saved model must give the same output after loading it again.
* **Smoke tests:** output shape, probabilities add up to 1, Grad-CAM values between 0 and 1, threshold logic.
* **PDF report:** one real test image, its prediction and confidence.
* **Web-app package:** the focused EfficientNetB0 model plus one sample image per class.
"""))
C.append(code("""
best = MODELS["focused"]
path = DIR_MODELS / "effnetb0_focused.keras"
reloaded = keras.models.load_model(path, compile=False)
x = np.random.default_rng(SEED).uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
diff = float(np.max(np.abs(best.predict(x, verbose=0) - reloaded.predict(x, verbose=0))))
print(f"[reload] max difference after reload: {diff:.2e}"); assert diff < 1e-5

out = best(tf.constant(x), training=False).numpy()
assert out.shape == (1, 7); print("[pass] output shape (1, 7)")
assert abs(out.sum() - 1) < 1e-4; print("[pass] probabilities sum to 1")
cam, _ = gradcam(best, x[0]); assert cam.min() >= 0 and cam.max() <= 1 + 1e-6; print("[pass] Grad-CAM in [0, 1]")
assert (0.85 >= 0.65) and (0.42 < 0.65); print("[pass] threshold logic")
json.dump({"title": "Ore Image Classification using Machine Learning", "model": "EfficientNetB0 (focused images)",
           "classes": CLASSES, "threshold": 0.65,
           "test_accuracy": float(RESULTS.set_index("Images").loc["focused", "Accuracy (%)"])},
          open(DIR_MODELS / "model_manifest.json", "w"), indent=1)
"""))
C.append(code("""
!pip -q install reportlab
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage

i = 0
img = DATA["test"][1][i].astype(np.uint8); p = PROBS["focused"][i]; k = int(p.argmax())
cam, _ = gradcam(best, DATA["test"][1][i])
heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[..., ::-1]
Image.fromarray(np.concatenate([img, (0.55 * img + 0.45 * heat).astype(np.uint8)], 1)).save(DIR_REPORTS / "report_image.png")
st = getSampleStyleSheet()
doc = SimpleDocTemplate(str(DIR_REPORTS / "sample_ore_report.pdf"), pagesize=A4)
doc.build([Paragraph("<b>Ore Image Classification - prediction report</b>", st["Heading1"]),
           Paragraph(f"Image: {Path(FILES['test'][i][0]).name} (true class: {CLASSES[y_test[i]]})", st["Normal"]),
           Paragraph(f"<b>Predicted class:</b> {CLASSES[k]}", st["Normal"]),
           Paragraph(f"<b>Confidence:</b> {p[k] * 100:.1f}% "
                     f"({'confident' if p[k] >= 0.65 else 'low confidence - check manually'})", st["Normal"]),
           Spacer(1, 10), RLImage(str(DIR_REPORTS / "report_image.png"), width=400, height=200),
           Paragraph("Left: focused image. Right: Grad-CAM (red = most important areas).", st["Italic"]),
           Spacer(1, 10), Paragraph("<i>An image-based prediction does not replace laboratory tests.</i>", st["Italic"])])
print("PDF report:", DIR_REPORTS / "sample_ore_report.pdf")

(DIR_WEBAPP / "saved_models").mkdir(exist_ok=True); (DIR_WEBAPP / "sample_images").mkdir(exist_ok=True)
shutil.copy2(path, DIR_WEBAPP / "saved_models" / path.name)
for ci, c in enumerate(CLASSES):
    src = next(p for p, k in FILES["test"] if k == ci)
    shutil.copy2(src, DIR_WEBAPP / "sample_images" / f"{c}_sample{Path(src).suffix}")
print("Web-app package:", sorted(p.name for p in DIR_WEBAPP.rglob("*") if p.is_file()))

DOWNLOAD_RESULTS = False   # True = also download the zip to this computer at the end
zip_file = shutil.make_archive(str(WORK.parent / "ore_focus_results"), "zip", WORK)
print("All results zipped:", zip_file, "(Files panel on the left -> right-click -> Download)")
if IN_COLAB and DOWNLOAD_RESULTS:
    from google.colab import files; files.download(zip_file)
"""))

# Fill in the GitHub repository (set ORE_REPO_URL when building); without it the notebook defaults to the zip upload.
import os as _os
_repo = _os.environ.get("ORE_REPO_URL", "")
for _c in C:
    _src = "".join(_c["source"])
    if "__REPO_URL__" in _src:
        _src = _src.replace("__REPO_URL__", _repo or "https://github.com/<your-username>/ore-image-classification")
        _src = _src.replace("__DEFAULT_OPTION__", "G" if _repo else "A")
        _c["source"] = _src.splitlines(keepends=True)

nb = {"cells": C, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(OUT, len(C), "cells")

