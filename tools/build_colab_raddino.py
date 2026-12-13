"""Build colab/CLEAR_v2_11_raddino_k8.ipynb: RAD-DINO, last 8 blocks fine-tuned (Colab T4, resumable)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})  # noqa: E731
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],  # noqa: E731
                                "source": s.strip("\n")})

md("""# CLEAR v2 · 11 — RAD-DINO, last 8 blocks fine-tuned (Colab)
Same recipe as the DINOv2 last-8-block run of the paper (seed 0), with RAD-DINO as encoder.
Training is checkpointed after every epoch in Google Drive: if Colab disconnects, **Run all** again and it resumes.
About 4-5 hours on one T4.""")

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
# 4) code + prepared NIH data (skipped if already present in this runtime)
import os
if not os.path.exists("/content/CLEAR-v2"):
    !git clone -q https://github.com/ILyes586/CLEAR-v2 /content/CLEAR-v2
!git -C /content/CLEAR-v2 pull -q
DATA = "/content/data"
if not os.path.exists(f"{DATA}/cache_256.npy"):
    !kaggle kernels output ahmedahmed07/clear-v2-01-preparation -p {DATA} --file-pattern "^(splits\.csv|cache_256\.npy)$"
!ls -la {DATA}
''')

code(r'''
# 5) RAD-DINO, last 8 blocks (resumes from the last saved epoch if the run was interrupted)
import sys, json, glob, time, importlib
sys.path.insert(0, "/content/CLEAR-v2")
import numpy as np, pandas as pd
import clearv2.model, clearv2.train
importlib.reload(clearv2.model); importlib.reload(clearv2.train)
from clearv2.train import run_training
df = pd.read_csv(f"{DATA}/splits.csv")
out = f"{WORK}/runs/raddino_partial_k8_s0"
if not os.path.exists(f"{out}/probs_test.csv"):
    info = run_training(dict(mode="partial", k=8, backbone="raddino", seed=0, img_size=224, num_workers=2),
                        df, f"{DATA}/cache_256.npy", out)
i = json.load(open(f"{out}/run_info.json"))
print("RAD-DINO last 8: val", round(i["val_macro_auroc"], 4), "test", round(i["test_macro_auroc"], 4), "| min", round(i["minutes"]))
''')

code(r'''
# 6) small zip to send back (predictions only)
import zipfile
z = f"{WORK}/results_11.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob(f"{out}/*"):
        if f.endswith((".csv", ".json")):
            zf.write(f, os.path.relpath(f, WORK))
print("Send this file:", z)
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "colab" / "CLEAR_v2_11_raddino_k8.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf8")
print(out)
