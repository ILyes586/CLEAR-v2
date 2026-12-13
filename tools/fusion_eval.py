"""Comparison encoders + DINOv2/RAD-DINO fusion on NIH test.

Single frozen encoders, feature fusion (Colab NB10), and late fusion p = w * p_DINOv2 + (1 - w) * p_RAD-DINO with
w chosen on the validation split only (grid 0..1, step 0.05). Outputs paper/tables/T12_*.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clearv2.data import DISEASES  # noqa: E402
from clearv2.metrics import bootstrap_ci, load_probs, paired_bootstrap, per_class  # noqa: E402

LOGS, COLAB = ROOT / "_kaggle_logs", ROOT / "_kaggle_logs" / "colab" / "runs"
TAB = ROOT / "paper" / "tables"
NB = 1000
W = np.round(np.linspace(0, 1, 21), 2)


def run(name):
    d = COLAB / name if (COLAB / name).exists() else next(LOGS.glob(f"*/runs/{name}"))
    return {s: load_probs(d / f"probs_{s}.csv", DISEASES) for s in ("val", "test")}


def macro(y, p):
    return float(per_class(y, p, DISEASES)["auroc"].mean())


def late(a, b):
    """Weight on a chosen on validation; returns (w, test probs, val curve, test curve)."""
    (ma, ya, _, pa), (mb, _, _, pb) = a["val"], b["val"]
    assert (ma.image.to_numpy() == mb.image.to_numpy()).all()
    cv = [macro(ya, w * pa + (1 - w) * pb) for w in W]
    w = float(W[int(np.argmax(cv))])
    (ta, yt, _, qa), (tb, _, _, qb) = a["test"], b["test"]
    assert (ta.image.to_numpy() == tb.image.to_numpy()).all()
    ct = [macro(yt, v * qa + (1 - v) * qb) for v in W]
    return w, w * qa + (1 - w) * qb, cv, ct


def ci_row(label, y, p, pat, extra=None):
    m = bootstrap_ci(y, p, pat, DISEASES, n_boot=NB).query("disease == 'MACRO'").iloc[0]
    return {"model": label, "auroc": m.auroc, "lo": m.auroc_lo, "hi": m.auroc_hi, "auprc": m.get("auprc", np.nan), **(extra or {})}


def main():
    R = {n: run(n) for n in ("frozen_s0", "dinov3_frozen_s0", "biomedclip_frozen_s0", "raddino_frozen_s0",
                             "fusion_dinov2_raddino_frozen_s0") if (COLAB / n).exists() or n == "frozen_s0"}
    FF = "fusion_dinov2_raddino_frozen_s0" in R
    meta, y, _, _ = R["frozen_s0"]["test"]
    pat = meta.patient.to_numpy()
    for n, r in R.items():
        assert (r["test"][0].image.to_numpy() == meta.image.to_numpy()).all(), n
    rows = [ci_row("DINOv2 frozen", y, R["frozen_s0"]["test"][3], pat),
            ci_row("DINOv3 frozen", y, R["dinov3_frozen_s0"]["test"][3], pat),
            ci_row("BiomedCLIP frozen", y, R["biomedclip_frozen_s0"]["test"][3], pat),
            ci_row("RAD-DINO frozen", y, R["raddino_frozen_s0"]["test"][3], pat),
            ] + ([ci_row("Feature fusion DINOv2+RAD-DINO (frozen)", y, R["fusion_dinov2_raddino_frozen_s0"]["test"][3], pat)]
                 if FF else [])
    curves, paired = [], []
    rd = R["raddino_frozen_s0"]
    w, p, cv, ct = late(R["frozen_s0"], rd)
    rows.append(ci_row("Late fusion DINOv2 frozen + RAD-DINO frozen", y, p, pat, {"w_dinov2": w}))
    curves += [{"pair": "frozen", "w": v, "val": a, "test": b} for v, a, b in zip(W, cv, ct)]
    if FF:
      paired.append({"comparison": "feature fusion - RAD-DINO frozen",
                   **paired_bootstrap(y, R["fusion_dinov2_raddino_frozen_s0"]["test"][3], rd["test"][3], pat, DISEASES,
                                      n_boot=NB).query("disease == 'MACRO'").iloc[0][["delta_auroc", "lo", "hi", "p"]].to_dict()})
    paired.append({"comparison": "late fusion (frozen) - RAD-DINO frozen",
                   **paired_bootstrap(y, p, rd["test"][3], pat, DISEASES, n_boot=NB)
                   .query("disease == 'MACRO'").iloc[0][["delta_auroc", "lo", "hi", "p"]].to_dict()})
    for cfg, lab in (("partial_k8", "last 8"), ("full", "full")):
        seeds = []
        for s in (0, 1, 2):
            a = run(f"{cfg}_s{s}")
            w, p, cv, ct = late(a, rd)
            seeds.append({"seed": s, "w_dinov2": w, "single": macro(y, a["test"][3]), "fused": macro(y, p)})
            curves += [{"pair": f"{cfg}_s{s}", "w": v, "val": c1, "test": c2} for v, c1, c2 in zip(W, cv, ct)]
            if s == 0:
                rows.append(ci_row(f"Late fusion DINOv2 {lab} (seed 0) + RAD-DINO frozen", y, p, pat, {"w_dinov2": w}))
                paired.append({"comparison": f"late fusion ({lab} s0 + RAD-DINO) - DINOv2 {lab} s0",
                               **paired_bootstrap(y, p, a["test"][3], pat, DISEASES, n_boot=NB)
                               .query("disease == 'MACRO'").iloc[0][["delta_auroc", "lo", "hi", "p"]].to_dict()})
        sd = pd.DataFrame(seeds)
        sd.to_csv(TAB / f"T12c_fusion_seeds_{cfg}.csv", index=False)
        print(cfg, sd.round(4).to_string(index=False), "\nmean", sd[["single", "fused"]].mean().round(4).to_dict(),
              "sd", sd[["single", "fused"]].std().round(4).to_dict())
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "T12_encoders_fusion.csv", index=False)
    pd.DataFrame(paired).to_csv(TAB / "T12b_fusion_paired.csv", index=False)
    pd.DataFrame(curves).to_csv(TAB / "T12d_fusion_weight_curves.csv", index=False)
    print(t.round(4).to_string(index=False))
    print(pd.DataFrame(paired).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
