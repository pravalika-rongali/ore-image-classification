"""Run a Colab notebook locally (FAST_MODE) to check every cell executes.

Shell lines (!pip ...) are skipped, display() maps to print, and plots are not shown.
Usage: python experiments/smoke_test_notebook.py colab/<notebook>.ipynb
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

nb_path = Path(sys.argv[1])
FULL = "--full" in sys.argv          # --full: run with the notebook's real settings (FAST_MODE stays False)
cells = [c for c in json.loads(nb_path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
os.environ.setdefault("ORE_SPLIT_DIR", r"E:\FYP\dataset_split_70_15_15")
os.environ.setdefault("ORE_WORK", r"E:\FYP\colab\full_run\work" if FULL else r"E:\FYP\colab\smoke_work\work")
g = {"display": lambda x: print(x), "__name__": "__main__"}
for i, c in enumerate(cells):
    src = "".join(c["source"])
    src = re.sub(r"^(\s*)!.*$", r"\1pass", src, flags=re.M)
    if not FULL:
        src = src.replace("FAST_MODE = False", "FAST_MODE = True")
    t0 = time.time()
    print(f"\n######## cell {i + 1}/{len(cells)}: {src.strip().splitlines()[0][:80]}", flush=True)
    exec(compile(src, f"cell{i + 1}", "exec"), g)
    print(f"######## ok ({time.time() - t0:.0f}s)", flush=True)
print("\nALL CELLS RAN")
