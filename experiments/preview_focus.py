"""Before/after grid for the ore-focusing step: original | ore mask | focused image."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image

from src.preprocessing.focus import focus_image, plain_resize

D = ROOT / "dataset_split_70_15_15"
SAMPLES = sys.argv[2:] or ["train/chrysocolla/0002.jpg", "train/malachite/0004.jpg", "test/malachite/0003.jpg",
                           "train/bornite/0008.jpg", "train/pyrite/0005.jpg", "train/muscovite/0004.jpg"]
OUT = Path(sys.argv[1])
rows = []
for rel in SAMPLES:
    img = np.array(Image.open(D / rel).convert("RGB"))
    foc, m, info = focus_image(img)
    base = plain_resize(img)
    mask_vis = np.dstack([m * 255] * 3).astype(np.uint8)
    row = np.concatenate([base, np.full((224, 6, 3), 255, np.uint8), mask_vis,
                          np.full((224, 6, 3), 255, np.uint8), foc], axis=1)
    cv2.putText(row, rel.split("/", 1)[1], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
    rows.append(row)
    rows.append(np.full((6, row.shape[1], 3), 255, np.uint8))
Image.fromarray(np.concatenate(rows, axis=0)).save(OUT)
print(OUT)
