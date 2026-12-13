"""Build colab/CLEAR_v2_10_fusion.ipynb: feature-level fusion of frozen DINOv2 + RAD-DINO (Colab T4)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})  # noqa: E731
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],  # noqa: E731
                                "source": s.strip("\n")})

md("""# CLEAR v2 · 10 — Feature fusion: DINOv2 + RAD-DINO (Colab)
Frozen DINOv2 features (natural images) and frozen RAD-DINO features (chest radiographs) are concatenated
(2 × 1536 = 3072-d) and the same MLP head is trained on them, with the same recipe and the same official NIH split.

**Steps:** Runtime → Change runtime type → **T4 GPU** → Runtime → **Run all**; upload `kaggle.json` if asked.
Needs the RAD-DINO run of notebook 08 in `MyDrive/CLEAR_v2_colab08`. About 15 minutes.""")

code(r'''
# 1) GPU + Google Drive
import torch, os
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
print("GPU:", torch.cuda.get_device_name(0))
from google.colab import drive
drive.mount("/content/drive")
WORK = "/content/drive/MyDrive/CLEAR_v2_colab08"
assert os.path.exists(f"{WORK}/runs/raddino_frozen_s0/features.npz"), "run notebook 08 first"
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
DATA = "/content/data"
if not os.path.exists(f"{DATA}/cache_256.npy"):
    !kaggle kernels output ahmedahmed07/clear-v2-01-preparation -p {DATA} --file-pattern "^(splits\.csv|cache_256\.npy)$"
!ls -la {DATA}
''')

code(r'''
# 5) frozen DINOv2 features (same encoder and recipe as the paper's frozen run, ~7 min)
import sys, json, glob, time
sys.path.insert(0, "/content/CLEAR-v2")
import numpy as np, pandas as pd
from clearv2.train import run_training
df = pd.read_csv(f"{DATA}/splits.csv")
out = f"{WORK}/runs/dinov2_frozen_s0"
if not os.path.exists(f"{out}/features.npz"):
    info = run_training(dict(mode="frozen", seed=0, img_size=224, num_workers=2), df, f"{DATA}/cache_256.npy", out)
print(json.load(open(f"{out}/run_info.json"))["test_macro_auroc"])
''')

code(r'''
# 6) feature fusion: concatenate the two frozen representations, train the same MLP head
import torch.nn as nn
from clearv2.data import DISEASES
from clearv2.metrics import save_probs, per_class
from clearv2.train import seed_everything, DEFAULTS
A = np.load(f"{WORK}/runs/dinov2_frozen_s0/features.npz"); B = np.load(f"{WORK}/runs/raddino_frozen_s0/features.npz")
F = {s: np.concatenate([A[s], B[s]], 1) for s in ("train", "val", "test")}
print({s: v.shape for s, v in F.items()})
part = {s: df[df.split == s] for s in ("train", "val", "test")}
Y = {s: part[s][DISEASES].to_numpy(np.float32) for s in part}
seed_everything(0); dev = "cuda"
head = nn.Sequential(nn.LayerNorm(3072), nn.Linear(3072, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, 14)).to(dev)
opt = torch.optim.AdamW(head.parameters(), lr=DEFAULTS["lr_head"], weight_decay=DEFAULTS["wd"])
Xtr, ytr = torch.tensor(F["train"]).to(dev), torch.tensor(Y["train"]).to(dev)
Xva = torch.tensor(F["val"]).to(dev)
macro = lambda y, z: float(per_class(y, z, DISEASES)["auroc"].mean())  # noqa: E731
best, best_state, bad, hist = -1, None, 0, []
g = torch.Generator(device="cpu").manual_seed(0); t0 = time.time()
for ep in range(DEFAULTS["head_epochs"]):
    head.train(); perm = torch.randperm(len(Xtr), generator=g)
    for i in range(0, len(perm), 512):
        b = perm[i:i + 512].to(dev)
        loss = nn.functional.binary_cross_entropy_with_logits(head(Xtr[b]), ytr[b])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        auc = macro(Y["val"], head(Xva).cpu().numpy())
    hist.append({"epoch": ep + 1, "train_loss": float(loss.detach()), "val_macro_auroc": auc})
    if auc > best + 1e-4:
        best, bad, best_state = auc, 0, {k: v.detach().clone() for k, v in head.state_dict().items()}
    else:
        bad += 1
        if bad >= 2 * DEFAULTS["patience"]:
            break
head.load_state_dict(best_state); head.eval()
fo = f"{WORK}/runs/fusion_dinov2_raddino_frozen_s0"; os.makedirs(fo, exist_ok=True)
res = {}
with torch.no_grad():
    for s in ("val", "test"):
        z = head(torch.tensor(F[s]).to(dev)).cpu().numpy()
        save_probs(f"{fo}/probs_{s}.csv", part[s], Y[s], z, DISEASES)
        res[f"{s}_macro_auroc"] = macro(Y[s], z)
pd.DataFrame(hist).to_csv(f"{fo}/history.csv", index=False)
json.dump({"mode": "feature_fusion", "parts": ["dinov2_frozen_s0", "raddino_frozen_s0"], "in_dim": 3072,
           "trainable_params": sum(p.numel() for p in head.parameters()), "minutes": (time.time() - t0) / 60, **res},
          open(f"{fo}/run_info.json", "w"), indent=2)
print(res)
''')

code(r'''
# 7) summary + small zip to send back (predictions only, no features)
import zipfile
rows = []
for f in sorted(glob.glob(f"{WORK}/runs/*/run_info.json")):
    i = json.load(open(f)); rows.append({"run": os.path.basename(os.path.dirname(f)),
                                          "val": i.get("val_macro_auroc"), "test": i.get("test_macro_auroc")})
print(pd.DataFrame(rows).round(4))
z = f"{WORK}/results_08_10.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob(f"{WORK}/runs/*/*"):
        if not f.endswith(".npz"):
            zf.write(f, os.path.relpath(f, WORK))
print("Send this file:", z)
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "colab" / "CLEAR_v2_10_fusion.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf8")
print(out)
