"""Build colab/CLEAR_v2_08_encoders_frozen.ipynb: frozen RAD-DINO / DINOv3 / BiomedCLIP on Colab (T4)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""# CLEAR v2 · 08 — Frozen comparison encoders (Colab)
RAD-DINO, DINOv3 and BiomedCLIP, frozen encoder + the same MLP head, same official NIH split as the paper.

**Steps:** Runtime → Change runtime type → **T4 GPU** → Runtime → **Run all**.
Upload `kaggle.json` when cell 3 asks for it. Results are saved in Google Drive (`MyDrive/CLEAR_v2_colab08`);
if Colab disconnects, just **Run all** again: finished encoders are skipped.""")

code(r'''
# 1) GPU + Google Drive
import torch, os
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
print("GPU:", torch.cuda.get_device_name(0))
from google.colab import drive
drive.mount("/content/drive")
WORK = "/content/drive/MyDrive/CLEAR_v2_colab08"
os.makedirs(WORK, exist_ok=True)
''')

code(r'''
# 2) libraries
!pip -q install -U "timm>=1.0.20" open_clip_torch "kaggle>=1.7"
''')

code(r'''
# 3) Kaggle key (uploaded by you, never stored in Drive)
import os
if not os.path.exists("/root/.kaggle/kaggle.json"):
    from google.colab import files
    up = files.upload()                      # choose kaggle.json
    os.makedirs("/root/.kaggle", exist_ok=True)
    with open("/root/.kaggle/kaggle.json", "wb") as f:
        f.write(up[next(iter(up))])
    os.chmod("/root/.kaggle/kaggle.json", 0o600)
print("kaggle key OK")
''')

code(r'''
# 4) code (public GitHub) + prepared NIH data (Kaggle notebook 01 output: splits + 256 px image cache, ~7 GB)
import os
if not os.path.exists("/content/CLEAR-v2"):
    !git clone -q https://github.com/ILyes586/CLEAR-v2 /content/CLEAR-v2
DATA = "/content/data"
if not os.path.exists(f"{DATA}/cache_256.npy"):
    !kaggle kernels output ahmedahmed07/clear-v2-01-preparation -p {DATA} --file-pattern "^(splits\.csv|cache_256\.npy)$"
!ls -la {DATA}
''')

code(r'''
# 5) run the three frozen encoders (about 20-40 min each on a T4)
import sys, json, glob, time
sys.path.insert(0, "/content/CLEAR-v2")
import numpy as np, pandas as pd
from clearv2.train import run_training
df = pd.read_csv(f"{DATA}/splits.csv")
cache = f"{DATA}/cache_256.npy"
for b in ("raddino", "dinov3", "biomedclip"):
    out = f"{WORK}/runs/{b}_frozen_s0"
    if os.path.exists(f"{out}/probs_test.csv"):
        print("done already:", b); continue
    print("\n=====", b, time.strftime("%H:%M"))
    info = run_training(dict(mode="frozen", backbone=b, seed=0, img_size=224, num_workers=2), df, cache, out)
    print(b, "test macro-AUROC", round(info["test_macro_auroc"], 4), "| minutes", round(info["minutes"], 1))
''')

code(r'''
# 6) summary + small zip to send back (predictions only, no features)
import zipfile
rows = []
for f in sorted(glob.glob(f"{WORK}/runs/*/run_info.json")):
    i = json.load(open(f)); rows.append({"run": os.path.basename(os.path.dirname(f)),
                                          "val": i.get("val_macro_auroc"), "test": i.get("test_macro_auroc"), "min": i.get("minutes")})
print(pd.DataFrame(rows).round(4))
z = f"{WORK}/results_08.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob(f"{WORK}/runs/*/*"):
        if not f.endswith(".npz"):
            zf.write(f, os.path.relpath(f, WORK))
print("Send this file:", z)
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "colab" / "CLEAR_v2_08_encoders_frozen.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf8")
print(out)
