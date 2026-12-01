"""
Build the Google Colab deliverables:
  colab/Ore_Classification_Full_Pipeline_Colab.ipynb  - notebook that runs the whole pipeline
  colab/Ore_Colab_Bundle.zip                           - project code + 70/15/15 dataset it needs

The notebook runs the SAME project scripts used locally (no re-implemented code):
tests -> run_full_comparison_experiments.py (train + evaluate 5 models) ->
experiments/run_calibration_robustness.py -> results tables and figures.
"""
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab"
OUT.mkdir(exist_ok=True)

INCLUDE = ["src", "experiments", "tests", "configs", "app", "dataset_split_70_15_15"]
FILES = ["run_full_comparison_experiments.py", "requirements.txt"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}


def build_bundle():
    zpath = OUT / "Ore_Colab_Bundle.zip"
    n = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for d in INCLUDE:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file() and not SKIP_PARTS & set(p.parts):
                    comp = zipfile.ZIP_STORED if p.suffix.lower() in (".jpg", ".jpeg", ".png") else zipfile.ZIP_DEFLATED
                    z.write(p, f"FYP/{p.relative_to(ROOT).as_posix()}", compress_type=comp)
                    n += 1
        for f in FILES:
            z.write(ROOT / f, f"FYP/{f}")
            n += 1
    return zpath, n


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# Ore Image Classification using Machine Learning: full pipeline (Google Colab)
**Rongali Pravalika (BT22ECE029)** · Supervisor: **Dr. Vipin Kamble** · Dept. of ECE, VNIT Nagpur

This notebook runs the project's own scripts end to end:

1. Dataset integrity tests
2. Train and evaluate five models on the 70/15/15 split (EfficientNetB0, EfficientNetB0 + CBAM, MobileNetV2, MobileNet, AlexNet)
3. Calibration (temperature scaling fitted on the validation set) and robustness (13 image degradations)
4. Results tables and figures, then a zip of all outputs

**Before you start:** *Runtime → Change runtime type → T4 GPU*. You need `Ore_Colab_Bundle.zip` (project code + dataset).

Results will be close to, but not bit-identical with, the local CPU run: GPU arithmetic and library versions differ.
"""),
    md("## 1. Check the GPU"),
    code("""
import tensorflow as tf
print("TensorFlow", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU") or "none - switch the runtime to GPU for faster training")
"""),
    md("""
## 2. Load the project bundle
Option A (default): upload `Ore_Colab_Bundle.zip` from your computer when prompted.
Option B: if the zip is in your Google Drive, set `DRIVE_ZIP` to its path instead.
"""),
    code("""
import os, zipfile, shutil
DRIVE_ZIP = ""   # e.g. "/content/drive/MyDrive/Ore_Colab_Bundle.zip"

if DRIVE_ZIP:
    from google.colab import drive
    drive.mount("/content/drive")
    zip_path = DRIVE_ZIP
else:
    from google.colab import files
    uploaded = files.upload()          # choose Ore_Colab_Bundle.zip
    zip_path = next(iter(uploaded))

shutil.rmtree("/content/FYP", ignore_errors=True)
with zipfile.ZipFile(zip_path) as z:
    z.extractall("/content")
os.chdir("/content/FYP")
print(sorted(os.listdir(".")))
"""),
    md("## 3. Point the config at the Colab paths and install requirements"),
    code("""
import re, pathlib
cfg = pathlib.Path("configs/config.yaml")
cfg.write_text(re.sub(r"[eE]:/FYP", "/content/FYP", cfg.read_text()))
print([l for l in cfg.read_text().splitlines() if "/content/FYP" in l][:4])
!pip -q install pyyaml opencv-python-headless seaborn scikit-learn scipy
"""),
    md("## 4. Dataset integrity tests (class folders, no split overlap, generator shapes)"),
    code("!python tests/test_dataset.py -v"),
    md("""
## 5. Train and evaluate all five models
Two-phase training for the pretrained models: head at Adam 1e-3 with the backbone frozen, then the top layers
fine-tuned at 1e-5. AlexNet is trained from scratch. Takes roughly 10-20 minutes on a T4 GPU.
"""),
    code("!python run_full_comparison_experiments.py"),
    code("""
# The calibration/robustness runner reads outputs/; copy this run's checkpoints and metrics there
import shutil
for sub in ("saved_models", "reports", "plots", "gradcam"):
    src = pathlib.Path("ore_classification_results") / sub
    if src.exists():
        shutil.copytree(src, pathlib.Path("outputs") / sub, dirs_exist_ok=True)
import pandas as pd
pd.read_csv("outputs/reports/model_comparison_table.csv")
"""),
    md("""
## 6. Calibration and robustness
The temperature T is fitted on the validation set only; every metric is reported on the 143-image test set.
"""),
    code("!python experiments/run_calibration_robustness.py"),
    md("## 7. Results"),
    code("""
from IPython.display import Image, display
E = pathlib.Path("outputs/experiments")
print("Reproduction check (saved vs re-evaluated test accuracy):")
display(pd.read_csv(E / "reproduction_check.csv"))
print("Calibration (T fitted on validation, metrics on test):")
display(pd.read_csv(E / "calibration/calibration_summary.csv"))
print("Selective prediction at confidence threshold 0.65:")
display(pd.read_csv(E / "calibration/selective_prediction.csv"))
print("Robustness: test accuracy (%) under image degradations:")
display(pd.read_csv(E / "robustness/robustness_summary.csv"))
"""),
    code("""
for p in [E / "calibration/reliability_EfficientNetB0.png", E / "calibration/reliability_MobileNetV2.png",
          E / "robustness/robustness_comparison.png", pathlib.Path("outputs/plots/model_comparison_barchart.png")]:
    if p.exists():
        print(p); display(Image(str(p), width=900))
"""),
    md("## 8. Download all outputs"),
    code("""
shutil.make_archive("/content/Ore_Colab_Outputs", "zip", "outputs")
from google.colab import files
files.download("/content/Ore_Colab_Outputs.zip")
"""),
]


def build_notebook():
    nb = {"cells": CELLS, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    path = OUT / "Ore_Classification_Full_Pipeline_Colab.ipynb"
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(build_notebook())
    z, n = build_bundle()
    print(z, n, "files", round(z.stat().st_size / 1e6, 1), "MB")
