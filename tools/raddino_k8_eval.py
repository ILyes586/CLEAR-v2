"""RAD-DINO with its last 8 blocks fine-tuned (Colab NB11, seed 0) versus DINOv2 last 8 on the NIH test set.

Patient bootstrap CI, paired bootstrap against DINOv2 last 8 (seed 0) and RAD-DINO frozen, and late fusion
DINOv2 last 8 + RAD-DINO last 8 with the weight chosen on validation only. Outputs paper/tables/T12e_raddino_k8*.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from fusion_eval import DISEASES, NB, TAB, ci_row, late, macro, run  # noqa: E402
from clearv2.metrics import paired_bootstrap  # noqa: E402


def pb(y, p1, p2, pat):
    return paired_bootstrap(y, p1, p2, pat, DISEASES, n_boot=NB).query("disease == 'MACRO'").iloc[0][
        ["delta_auroc", "lo", "hi", "p"]].to_dict()


def main():
    rk8, rfz, dk8 = run("raddino_partial_k8_s0"), run("raddino_frozen_s0"), run("partial_k8_s0")
    meta, y, _, _ = dk8["test"]
    pat = meta.patient.to_numpy()
    for r in (rk8, rfz):
        assert (r["test"][0].image.to_numpy() == meta.image.to_numpy()).all()
    rows = [ci_row("RAD-DINO last 8 (seed 0)", y, rk8["test"][3], pat),
            ci_row("DINOv2 last 8 (seed 0)", y, dk8["test"][3], pat)]
    w, p, cv, ct = late(dk8, rk8)
    rows.append(ci_row("Late fusion DINOv2 last 8 + RAD-DINO last 8", y, p, pat, {"w_dinov2": w}))
    w0, p0, _, _ = late(dk8, rfz)
    paired = [
        {"comparison": "RAD-DINO last 8 - DINOv2 last 8 (s0)", **pb(y, rk8["test"][3], dk8["test"][3], pat)},
        {"comparison": "RAD-DINO last 8 - RAD-DINO frozen", **pb(y, rk8["test"][3], rfz["test"][3], pat)},
        {"comparison": "late fusion (both last 8) - RAD-DINO last 8", **pb(y, p, rk8["test"][3], pat)},
        {"comparison": "late fusion (both last 8) - late fusion (DINOv2 last 8 + RAD-DINO frozen)",
         **pb(y, p, p0, pat)},
    ]
    seeds = [macro(y, run(f"partial_k8_s{s}")["test"][3]) for s in (0, 1, 2)]
    t, pr = pd.DataFrame(rows), pd.DataFrame(paired)
    t.to_csv(TAB / "T12e_raddino_k8.csv", index=False)
    pr.to_csv(TAB / "T12e_raddino_k8_paired.csv", index=False)
    pd.DataFrame({"w": cv and list(np.round(np.linspace(0, 1, 21), 2)), "val": cv, "test": ct}).to_csv(
        TAB / "T12e_raddino_k8_weight_curve.csv", index=False)
    print(t.round(4).to_string(index=False))
    print(pr.round(4).to_string(index=False))
    print("DINOv2 last 8 seeds", np.round(seeds, 4), "mean %.4f sd %.4f" % (np.mean(seeds), np.std(seeds, ddof=1)))
    print("late fusion DINOv2 k8 + RAD-DINO frozen (s0): w=%.2f auroc=%.4f" % (w0, macro(y, p0)))


if __name__ == "__main__":
    main()
