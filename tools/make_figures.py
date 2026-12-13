"""Génère les figures et tableaux du papier à partir des résultats téléchargés (_kaggle_logs/), sans GPU.

Usage :  python tools/make_figures.py [--logs _kaggle_logs] [--out paper]
Sorties : paper/figures/*.pdf|png  et  paper/tables/*.csv|tex
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clearv2.metrics import apply_temperature, ece, fit_temperature, load_probs  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

# palette de référence (slots catégoriels, encres de texte)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

LABEL = {"frozen": "Frozen + MLP head", "partial_k4": "Partial (last 4 blocks)",
         "partial_k8": "Partial (last 8 blocks)", "full": "Full fine-tuning", "lora": "LoRA (r=8)",
         "logreg": "Logistic regression (frozen feat.)", "xgboost": "XGBoost (frozen feat.)"}
ORDER = ["logreg", "xgboost", "frozen", "lora", "partial_k4", "partial_k8", "full"]
LOGREG_PARAMS = 14 * (1536 + 1)


# ----------------------------------------------------------------------------- utilitaires
def diseases_of(path) -> list[str]:
    cols = pd.read_csv(path, nrows=0).columns
    return [c[6:] for c in cols if c.startswith("label_")]


def macro(fn, y, p):
    return float(np.nanmean([fn(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)]))


def fmt_ci(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def to_latex(df: pd.DataFrame, path: Path, caption: str, label: str, align: str | None = None):
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("<", "$<$")  # noqa: E731
    align = align or "l" + "r" * (df.shape[1] - 1)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in df.astype(str).itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(fig, out: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- chargement
def collect_runs(logs: Path) -> pd.DataFrame:
    rows, seen = [], set()
    for f in sorted(logs.glob("*/runs/*/probs_test.csv")):
        name = f.parent.name
        name = ("loralrd_" + name[5:]) if name.startswith("lora_s") else name.replace("lora5e4_", "lora_")
        if name in seen:
            continue
        seen.add(name)
        m = re.match(r"(.+)_s(\d+)$", name)
        cfg, seed = (m.group(1), int(m.group(2))) if m else (name, 0)
        info = json.loads((f.parent / "run_info.json").read_text()) if (f.parent / "run_info.json").exists() else {}
        rows.append({"run": name, "config": cfg, "seed": seed, "path": f,
                     "trainable_params": info.get("trainable_params", LOGREG_PARAMS if cfg == "logreg" else np.nan),
                     "minutes": info.get("minutes", np.nan)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- T2 + F2 : profondeur
def depth_table(runs: pd.DataFrame, tables: Path, figs: Path):
    dis = diseases_of(runs.path.iloc[0])
    probs, recs = {}, []
    for r in runs.itertuples():
        df, y, z, p = load_probs(r.path, dis)
        probs[r.run] = (df["image"].to_numpy(), y, p)
        recs.append({"run": r.run, "config": r.config, "seed": r.seed, "trainable_params": r.trainable_params,
                     "minutes": r.minutes, "auroc": macro(roc_auc_score, y, p),
                     "auprc": macro(average_precision_score, y, p)})
    per = pd.DataFrame(recs)
    per.to_csv(tables / "depth_per_run.csv", index=False)

    rows = []
    for cfg in ORDER:
        g = per[per.config == cfg]
        if g.empty:
            continue
        ens_auroc = ens_auprc = np.nan
        if len(g) > 1:  # ensemble : moyenne des probabilités des seeds (mêmes images, même ordre vérifié)
            ims, y0, _ = probs[g.run.iloc[0]]
            ps = []
            for run in g.run:
                im, y, p = probs[run]
                assert (im == ims).all()
                ps.append(p)
            pm = np.mean(ps, 0)
            ens_auroc, ens_auprc = macro(roc_auc_score, y0, pm), macro(average_precision_score, y0, pm)
        rows.append({"config": cfg, "method": LABEL[cfg], "seeds": len(g),
                     "trainable_M": g.trainable_params.iloc[0] / 1e6, "minutes": g.minutes.mean(),
                     "auroc_mean": g.auroc.mean(), "auroc_std": g.auroc.std(ddof=1) if len(g) > 1 else np.nan,
                     "auprc_mean": g.auprc.mean(), "auprc_std": g.auprc.std(ddof=1) if len(g) > 1 else np.nan,
                     "ens_auroc": ens_auroc, "ens_auprc": ens_auprc})
    t = pd.DataFrame(rows)
    t.to_csv(tables / "T2_depth.csv", index=False)

    pm_ = lambda m, s, d=3: f"{m:.{d}f}" if np.isnan(s) else f"{m:.{d}f} ± {s:.{d}f}"  # noqa: E731
    lx = pd.DataFrame({
        "Method": t.method,
        "Trainable (M)": [("—" if np.isnan(v) else f"{v:.2f}") for v in t.trainable_M],
        "Train time (min)": [f"{v:.0f}" if v >= 1 else f"{v:.1f}" for v in t.minutes],
        "Seeds": t.seeds,
        "Macro AUROC": [pm_(m, s) for m, s in zip(t.auroc_mean, t.auroc_std)],
        "Macro AUPRC": [pm_(m, s) for m, s in zip(t.auprc_mean, t.auprc_std)],
        "Ensemble AUROC": [("—" if np.isnan(v) else f"{v:.3f}") for v in t.ens_auroc],
    })
    to_latex(lx, tables / "T2_depth.tex",
             "Fine-tuning depth on the official ChestX-ray14 test split (25{,}596 images). Mean ± SD over seeds; "
             "ensemble = average of seed probabilities. Train time on 2$\\times$T4; classical baselines exclude feature extraction.",
             "tab:depth")

    # F2 : AUROC vs paramètres entraînables
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    chain = ["frozen", "partial_k4", "partial_k8", "full"]
    tc = t.set_index("config")
    ax.plot([tc.trainable_M[c] for c in chain], [tc.auroc_mean[c] for c in chain], color=C1, lw=2, zorder=2)
    for cfg, col in [(c, C1) for c in chain] + [("lora", C2)]:
        g = per[per.config == cfg]
        ax.scatter(g.trainable_params / 1e6, g.auroc, s=14, color=col, alpha=0.45, lw=0, zorder=3)
        ax.errorbar(tc.trainable_M[cfg], tc.auroc_mean[cfg], yerr=0 if np.isnan(tc.auroc_std[cfg]) else tc.auroc_std[cfg],
                    fmt="o", ms=7, color=col, mec="white", mew=1.5, capsize=3, zorder=4)
    lab = {"frozen": ("Frozen", (6, -12)), "partial_k4": ("k = 4", (6, -13)), "partial_k8": ("k = 8", (-14, 8)),
           "full": ("Full", (-8, -14)), "lora": ("LoRA r=8", (6, -4))}
    for cfg, (txt, off) in lab.items():
        ax.annotate(txt, (tc.trainable_M[cfg], tc.auroc_mean[cfg]), xytext=off, textcoords="offset points",
                    fontsize=8, color=INK)
    for cfg, ls in [("logreg", "--"), ("xgboost", ":")]:
        if cfg in tc.index:
            ax.axhline(tc.auroc_mean[cfg], color=INK2, lw=1, ls=ls, zorder=1)
            ax.text(95, tc.auroc_mean[cfg] + 0.002, LABEL[cfg].split(" (")[0], ha="right", fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 100)
    ax.set_xlabel("Trainable parameters (millions, log scale)")
    ax.set_ylabel("Macro AUROC (test)")
    save(fig, figs, "F2_depth_auroc_vs_params")
    return per, t


# ----------------------------------------------------------------------------- F3 : calibration
def reliability(runs: pd.DataFrame, figs: Path, tables: Path, run="full_s0", n_bins=12):
    r = runs.set_index("run").loc[run]
    dis = diseases_of(r.path)
    _, yv, zv, _ = load_probs(Path(r.path).with_name("probs_val.csv"), dis)
    _, yt, zt, pt = load_probs(r.path, dis)
    T = fit_temperature(zv, yv)
    pc = apply_temperature(zt, T)
    pd.DataFrame({"disease": dis, "temperature": T,
                  "ece_raw": [ece(yt[:, j], pt[:, j]) for j in range(len(dis))],
                  "ece_cal": [ece(yt[:, j], pc[:, j]) for j in range(len(dis))]}).to_csv(tables / "calibration_full_s0.csv", index=False)

    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    y, lo = yt.ravel(), 1e-3
    for p, col, name in [(pt.ravel(), C1, "Raw"), (pc.ravel(), C2, "Temperature-scaled")]:
        bins = np.array_split(np.argsort(p), n_bins)
        mp = np.array([p[b].mean() for b in bins]); fo = np.array([y[b].mean() for b in bins])
        e = float(sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in bins) / len(p))
        ax.plot(mp, np.maximum(fo, lo), "-o", color=col, lw=2, ms=5, mec="white", mew=1, label=f"{name} (pooled ECE {e:.3f})")
    ax.plot([lo, 1], [lo, 1], color=INK2, lw=1, ls="--", zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.legend(frameon=False, loc="lower right")
    save(fig, figs, "F3_reliability_full")


# ----------------------------------------------------------------------------- T3, T4, T5, T7 depuis 04
def eval_tables(logs: Path, tables: Path):
    ev = logs / "04-evaluation-xai"
    ci = pd.read_csv(ev / "ci_per_run.csv")
    f = ci[ci.run == "full_s0"].copy()
    f["_m"] = f.disease == "MACRO"
    f = f.sort_values(["_m", "auroc"], ascending=[True, False])
    lx = pd.DataFrame({"Finding": f.disease.str.replace("_", " ").replace({"MACRO": "Macro average"}),
                       "Positives": [("—" if m else f"{int(n)}") for n, m in zip(f.n_pos, f._m)],
                       "Prev. (%)": [("—" if m else f"{100 * v:.1f}") for v, m in zip(f.prevalence, f._m)],
                       "AUROC [95% CI]": [fmt_ci(a, b, c) for a, b, c in zip(f.auroc, f.auroc_lo, f.auroc_hi)],
                       "AUPRC [95% CI]": [fmt_ci(a, b, c) for a, b, c in zip(f.auprc, f.auprc_lo, f.auprc_hi)]})
    lx.to_csv(tables / "T3_per_class_full.csv", index=False)
    to_latex(lx, tables / "T3_per_class_full.tex",
             "Per-finding test performance of full fine-tuning (seed 0). 95\\% CIs from patient-level bootstrap.", "tab:perclass")

    pc = pd.read_csv(ev / "paired_comparisons.csv")
    m = pc[pc.disease == "MACRO"].copy()
    m["cfg"] = m.vs.str.replace(r"_s\d+$", "", regex=True)
    # LoRA row recomputed locally for the final LoRA recipe (adapter lr 5e-4, seed 0) vs full_s0
    lp = sorted(logs.glob("*/runs/lora5e4_s0/probs_test.csv"))
    if lp:
        import sys
        sys.path.insert(0, str(ROOT))
        from clearv2.metrics import paired_bootstrap
        fp = next(logs.glob("*/runs/full_s0/probs_test.csv"))
        dis = diseases_of(fp)
        a_, y_, _, pa = load_probs(fp, dis)
        b_, _, _, pb = load_probs(lp[0], dis)
        assert (a_["image"].to_numpy() == b_["image"].to_numpy()).all()
        r = paired_bootstrap(y_, pa, pb, a_["patient"].to_numpy(), dis, n_boot=1000, seed=0)
        r = r[r.disease == "MACRO"].iloc[0]
        m = m[m.cfg != "lora"]
        m.loc[len(m) + 100] = {"vs": "lora5e4_s0", "disease": "MACRO", "delta_auroc": r.delta_auroc, "lo": r.lo,
                              "hi": r.hi, "p": r.p, "p_holm": np.nan, "cfg": "lora"}
    m = m.sort_values("delta_auroc")
    lx = pd.DataFrame({"Compared with full FT": m.cfg.map(LABEL),
                       "$\\Delta$ macro AUROC [95% CI]": [fmt_ci(a, b, c, 4) for a, b, c in zip(m.delta_auroc, m.lo, m.hi)],
                       "p (bootstrap)": [("<0.001" if p == 0 else f"{p:.2f}") for p in m.p]})
    lx.to_csv(tables / "T4_paired_macro.csv", index=False)
    to_latex(lx, tables / "T4_paired_macro.tex",
             "Paired patient-level bootstrap of macro AUROC, full fine-tuning minus each alternative (seed 0).", "tab:paired")

    op = pd.read_csv(ev / "operating_points.csv")
    s = op.groupby("rule").agg(sens=("sensitivity", "mean"), spec=("specificity", "mean"), ppv=("ppv", "mean"),
                               f1=("f1", "mean"), alerts=("alerts_per_1000", "sum"), cases=("cases_per_1000", "sum"))
    s = s.loc[[r for r in ["f1", "youden", "sens90"] if r in s.index]]
    lx = pd.DataFrame({"Threshold rule (val.)": s.index.map({"f1": "Max F1", "youden": "Youden J", "sens90": "Sensitivity $\\geq$ 0.90"}),
                       "Mean sens.": s.sens.map("{:.2f}".format), "Mean spec.": s.spec.map("{:.2f}".format),
                       "Mean PPV": s.ppv.map("{:.2f}".format),
                       "Alerts / image": (s.alerts / 1000).map("{:.2f}".format),
                       "True findings / image": (s.cases / 1000).map("{:.2f}".format)})
    lx.to_csv(tables / "T5_operating_points.csv", index=False)
    to_latex(lx, tables / "T5_operating_points.tex",
             "Alert burden of the full model on the test split, for three per-finding threshold rules chosen on validation. "
             "Averages over the 14 findings; alerts summed over findings.", "tab:alerts")

    sg = pd.read_csv(ev / "subgroups.csv")
    lx = pd.DataFrame({"Group": sg.group, "Value": sg.value, "Images": sg.n_images,
                       "Macro AUROC": sg.macro_auroc.map("{:.3f}".format), "Macro AUPRC": sg.macro_auprc.map("{:.3f}".format)})
    lx.to_csv(tables / "T7_subgroups.csv", index=False)
    to_latex(lx, tables / "T7_subgroups.tex", "Subgroup performance of full fine-tuning (seed 0).", "tab:subgroups", "llrrr")


# ----------------------------------------------------------------------------- T6 + F6 : XAI sur boîtes
METHODS = ["chefer", "ig", "gradcam", "rollout", "random"]
MNAME = {"chefer": "Chefer (grad.$\\times$attn.)", "ig": "Integrated Gradients", "gradcam": "Grad-CAM",
         "rollout": "Attention rollout", "random": "Random"}


def xai_tables(logs: Path, tables: Path, figs: Path, run="full_s0"):
    d = logs / "05-xai-boxes"
    s = pd.read_csv(d / "xai_boxes_summary.csv")
    te = pd.read_csv(d / "xai_boxes_tests.csv")
    s = s.merge(te, on=["run", "method"], how="left")
    s.to_csv(tables / "T6_xai_boxes_all_runs.csv", index=False)
    r = s[s.run == run].set_index("method").loc[METHODS]
    p = lambda v: "—" if pd.isna(v) else ("<1e-10" if v < 1e-10 else f"{v:.2g}")  # noqa: E731
    lx = pd.DataFrame({"Method": [MNAME[m] for m in METHODS],
                       "Box hit (%)": [f"{100*a:.1f} [{100*b:.1f}, {100*c:.1f}]" for a, b, c in zip(r.hit, r.hit_lo, r.hit_hi)],
                       "Energy in box": [fmt_ci(a, b, c, 2) for a, b, c in zip(r.energy_in_box, r.energy_in_box_lo, r.energy_in_box_hi)],
                       "Deletion AUC $\\downarrow$": [fmt_ci(a, b, c, 2) for a, b, c in zip(r.deletion_auc, r.deletion_auc_lo, r.deletion_auc_hi)],
                       "p hit vs random": [p(v) for v in r.p_mcnemar_hit]})
    lx.to_csv(tables / "T6_xai_boxes.csv", index=False)
    to_latex(lx, tables / "T6_xai_boxes.tex",
             "Explanation audit on all 984 radiologist bounding boxes (full fine-tuning). Hit = attribution peak inside the box; "
             "energy = fraction of positive attribution inside the box; deletion AUC normalised by the initial score (lower is better). "
             "Exact McNemar test against random.", "tab:xai")

    h = pd.read_csv(d / "xai_boxes_hit_per_class.csv", header=[0, 1], index_col=0)
    h = h[run][METHODS]
    h = h.loc[h["chefer"].sort_values(ascending=False).index]
    nbox = pd.read_csv(d / "xai_boxes_all.csv").query("run == @run and method == 'random'").label.value_counts()
    h.index = [f"{i.replace('_', ' ')} (n={nbox.get(i, 0)})" for i in h.index]
    h.to_csv(tables / "xai_hit_per_class_full.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.grid(False)
    im = ax.imshow(h.to_numpy(float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = float(h.iat[i, j])
            ax.text(j, i, f"{100*v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(METHODS)), [MNAME[m].replace(" (grad.$\\times$attn.)", "").replace("Integrated Gradients", "IG")
                                        .replace("Attention rollout", "Rollout") for m in METHODS])
    ax.set_yticks(range(h.shape[0]), h.index)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Box hit rate")
    cb.outline.set_visible(False)
    save(fig, figs, "F6_xai_hit_per_class")


# ----------------------------------------------------------------------------- seeds
def seeds_table(logs: Path, tables: Path):
    p = logs / "06-seeds" / "seeds_per_run.csv"
    if not p.exists():
        return
    w = pd.read_csv(p).pivot(index="config", columns="seed", values="macro_auroc")
    if {"full", "partial_k8"} <= set(w.index):
        diff = (w.loc["full"] - w.loc["partial_k8"]).rename("full_minus_k8")
        diff.to_csv(tables / "full_minus_k8_per_seed.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=str(ROOT / "_kaggle_logs"))
    ap.add_argument("--out", default=str(ROOT / "paper"))
    a = ap.parse_args()
    logs, out = Path(a.logs), Path(a.out)
    figs, tables = out / "figures", out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    runs = collect_runs(logs)
    print(f"{len(runs)} runs :", ", ".join(runs.run))
    per, t = depth_table(runs, tables, figs)
    print(t[["config", "seeds", "trainable_M", "minutes", "auroc_mean", "auroc_std", "auprc_mean", "auprc_std", "ens_auroc", "ens_auprc"]]
          .round(4).to_string(index=False))
    reliability(runs, figs, tables)
    eval_tables(logs, tables)
    xai_tables(logs, tables, figs)
    seeds_table(logs, tables)
    print("OK ->", figs, tables)


if __name__ == "__main__":
    main()
