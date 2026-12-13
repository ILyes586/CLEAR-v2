"""Pneumothorax chest-drain audit with NEATX non-expert drain labels (Zenodo 14944064, CC BY-NC-SA).

AUROC is computed for (positives WITH drain + all negatives) and (positives WITHOUT drain + all negatives),
per run, with a patient bootstrap of the difference. Also: Chefer/Grad-CAM box hit rate by drain status.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clearv2.metrics import _patient_groups  # noqa: E402

LOGS = ROOT / "_kaggle_logs"
D = pd.read_csv(ROOT / "data_ext/neatx/zen_nih.csv")[["Image Index", "Drain"]].rename(columns={"Image Index": "image", "Drain": "drain"})


def runs():
    for m in ("frozen", "lora", "partial_k4", "partial_k8", "full"):
        names = [f"{m}_s{s}" for s in range(3)] if m != "lora" else (
            sorted({p.name for p in LOGS.glob("*/runs/lora5e4_s*")}) or ["lora1e3_s0"])
        yield m, [next(LOGS.glob(f"*/runs/{n}/probs_test.csv")) for n in names if list(LOGS.glob(f"*/runs/{n}/probs_test.csv"))]


rows, B = [], 1000
for m, files in runs():
    P = [pd.read_csv(f) for f in files]
    df = P[0][["image", "patient", "label_Pneumothorax"]].merge(D, on="image", how="left")
    s = np.mean([p["prob_Pneumothorax"].to_numpy() for p in P], 0)   # seed-ensemble
    y = df.label_Pneumothorax.to_numpy()
    neg = y == 0
    w, wo = (y == 1) & (df.drain == 1).to_numpy(), (y == 1) & (df.drain == 0).to_numpy()
    unl = (y == 1) & df.drain.isna().to_numpy()

    def auc(mask, idx=None):
        mm = mask | neg
        if idx is not None:
            sel = np.zeros(len(y), bool); np.add.at(sel, idx, True)  # membership only (approximation for speed)
            cnt = np.bincount(idx, minlength=len(y))
            k = mm & (cnt > 0)
            return roc_auc_score(y[k], s[k], sample_weight=cnt[k])
        return roc_auc_score(y[mm], s[mm])
    g = _patient_groups(df.patient.to_numpy()); rng = np.random.default_rng(0)
    diffs = []
    for _ in range(B):
        idx = np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])
        diffs.append(auc(w, idx) - auc(wo, idx))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    rows.append({"regime": m, "n_seeds": len(P), "n_with": int(w.sum()), "n_without": int(wo.sum()), "n_unlabelled": int(unl.sum()),
                 "auroc_all": roc_auc_score(y, s), "auroc_with_drain": auc(w), "auroc_without_drain": auc(wo),
                 "auroc_unlabelled_pos": auc(unl), "gap": auc(w) - auc(wo), "gap_lo": lo, "gap_hi": hi})
t = pd.DataFrame(rows)
(ROOT / "paper/tables").mkdir(parents=True, exist_ok=True)
t.to_csv(ROOT / "paper/tables/T10_drain_audit.csv", index=False)
print(t.round(3).to_string(index=False))

# XAI hit rate by drain status (full_s0, Pneumothorax boxes)
x = pd.read_csv(LOGS / "05-xai-boxes/xai_boxes_all.csv")
x = x[(x.run == "full_s0") & (x.label == "Pneumothorax")].merge(D, on="image", how="left")
print(x.groupby(["method", "drain"], dropna=False)[["hit", "energy_in_box"]].agg(["mean", "count"]).round(3))
x.groupby(["method", "drain"], dropna=False)[["hit", "energy_in_box"]].mean().to_csv(ROOT / "paper/tables/T10b_drain_xai.csv")
