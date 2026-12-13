"""CPU analyses added for the paper revision.

1. Equivalence (TOST) of adaptation depths against full fine-tuning: seed-averaged macro AUROC difference,
   paired patient bootstrap, 90 % CI compared with an equivalence margin.
2. Decision curve analysis (net benefit) of the calibrated 3-seed full fine-tuning ensemble.

Run with the project venv:  python tools/extra_stats.py [--boot 1000]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clearv2.metrics import _patient_groups, apply_temperature, fit_temperature  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

LOGS = ROOT / "_kaggle_logs"
OUT_T = ROOT / "paper" / "tables"
OUT_F = ROOT / "paper" / "figures"
OVL = ROOT / "paper" / "overleaf" / "figures"
SEEDS = {"partial_k4": 3, "partial_k8": 3, "full": 3}
MARGIN = 0.005


def find_run(name: str) -> Path:
    hits = sorted(LOGS.glob(f"*/runs/{name}/probs_test.csv"))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0].parent


def load(name: str, split="test"):
    df = pd.read_csv(find_run(name) / f"probs_{split}.csv")
    dis = [c[6:] for c in df.columns if c.startswith("label_")]
    return df, dis, df[[f"label_{d}" for d in dis]].to_numpy(), df[[f"logit_{d}" for d in dis]].to_numpy()


def macro_auc(y, s, idx=None):
    if idx is not None:
        y, s = y[idx], s[idx]
    return np.nanmean([roc_auc_score(y[:, j], s[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan
                       for j in range(y.shape[1])])


# ----------------------------------------------------------------------------- 1. TOST
def tost(n_boot: int):
    runs = {m: [f"{m}_s{s}" for s in range(n)] for m, n in SEEDS.items()}
    lora = sorted(p.name for p in LOGS.glob("*/runs/lora5e4_s*"))
    if lora:
        runs["lora"] = lora
    elif list(LOGS.glob("*/runs/lora1e3_s0")):
        runs["lora"] = ["lora1e3_s0"]
    base, dis, y, _ = load("full_s0")
    order = base.image.to_numpy()
    probs = {}
    for m, names in runs.items():
        P = []
        for n in names:
            df, _, _, z = load(n)
            assert (df.image.to_numpy() == order).all(), n
            P.append(z)
        probs[m] = P
    groups = _patient_groups(base.patient.to_numpy())
    rng = np.random.default_rng(0)
    obs = {m: np.mean([macro_auc(y, z) for z in P]) for m, P in probs.items()}
    boot = {m: np.empty(n_boot) for m in probs}
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for m, P in probs.items():
            boot[m][b] = np.mean([macro_auc(y, z, idx) for z in P])
        if b % 100 == 0:
            print("boot", b, flush=True)
    rows = []
    for m in [k for k in probs if k != "full"]:
        d = boot[m] - boot["full"]
        lo90, hi90 = np.percentile(d, [5, 95])
        lo95, hi95 = np.percentile(d, [2.5, 97.5])
        rows.append({"comparison": f"{m} - full", "n_seeds": len(probs[m]), "delta": obs[m] - obs["full"],
                     "ci90_lo": lo90, "ci90_hi": hi90, "ci95_lo": lo95, "ci95_hi": hi95,
                     "equivalent_at_0.005": bool(lo90 > -MARGIN and hi90 < MARGIN),
                     "smallest_margin": float(max(abs(lo90), abs(hi90)))})
    t = pd.DataFrame(rows)
    OUT_T.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_T / "T8_tost.csv", index=False)
    print(t.round(4).to_string(index=False))
    return t


# ----------------------------------------------------------------------------- 2. decision curves
def net_benefit(y, p, t):
    n = len(y)
    pos = p >= t
    tp = np.sum(pos & (y == 1)) / n
    fp = np.sum(pos & (y == 0)) / n
    return tp - fp * t / (1 - t)


def decision_curves():
    names = [f"full_s{s}" for s in range(3)]
    zt, zv = [], []
    for n in names:
        df, dis, y, z = load(n, "test")
        dv, _, yv, z2 = load(n, "val")
        zt.append(z)
        zv.append(z2)
    zt, zv = np.mean(zt, 0), np.mean(zv, 0)
    T = fit_temperature(zv, yv)
    p = apply_temperature(zt, T)
    ts = np.linspace(0.01, 0.5, 50)
    rows = []
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(4, 4, figsize=(7.4, 7.2), sharex=True)
    for j, d in enumerate(dis):
        a = axes.flat[j]
        yy, pp = y[:, j], p[:, j]
        prev = yy.mean()
        nb_m = np.array([net_benefit(yy, pp, t) for t in ts])
        nb_all = prev - (1 - prev) * ts / (1 - ts)
        a.plot(ts, nb_m, color="#0b3f80", lw=1.6, label="Model")
        a.plot(ts, nb_all, color="#8a8a8a", lw=1, ls="--", label="Treat all")
        a.axhline(0, color="#444444", lw=0.8, label="Treat none")
        a.set_ylim(-0.25 * prev, 1.1 * prev)
        a.set_title(d.replace("_", " "), fontsize=8.5, fontweight="bold")
        better = (nb_m > np.maximum(nb_all, 0) + 1e-9)
        rng_t = ts[better]
        rows.append({"finding": d, "prevalence": prev,
                     "useful_from": float(rng_t.min()) if better.any() else np.nan,
                     "useful_to": float(rng_t.max()) if better.any() else np.nan,
                     "frac_thresholds_useful": float(better.mean()),
                     "nb_at_prev": float(net_benefit(yy, pp, max(prev, 0.011)))})
    for k in range(len(dis), 16):
        axes.flat[k].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[15].legend(h, l, loc="center", frameon=False, fontsize=9)
    for a in axes[-1]:
        a.set_xlabel("Threshold probability")
    for a in axes[:, 0]:
        a.set_ylabel("Net benefit")
    for k in (10, 11):                      # panels above the empty slots: show their x axis
        axes.flat[k].tick_params(labelbottom=True)
        axes.flat[k].set_xlabel("Threshold probability")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_F / f"F12_decision_curves.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    fig.savefig(OVL / "F12_decision_curves.pdf", bbox_inches="tight")
    t = pd.DataFrame(rows)
    t.to_csv(OUT_T / "T9_decision_curves.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--only", choices=["tost", "dca"], default=None)
    a = ap.parse_args()
    if a.only != "tost":
        decision_curves()
    if a.only != "dca":
        tost(a.boot)
