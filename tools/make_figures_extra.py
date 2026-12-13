"""Extra paper figures (architecture, ROC/PR per finding, training curves, per-finding depth, alert burden).

Run locally (no GPU):  python tools/make_figures_extra.py
Reads _kaggle_logs/*/runs/*/{probs_test.csv,history.csv} and 04-evaluation-xai/operating_points.csv,
writes PDF + PNG into paper/figures and paper/overleaf/figures.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

LOGS, OUT, OVL = ROOT / "_kaggle_logs", ROOT / "paper" / "figures", ROOT / "paper" / "overleaf" / "figures"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
ORANGE = "#f47230"
# sequential blue ramp = adaptation depth (light = frozen, dark = full)
DEPTH = {"frozen": "#a9c9f2", "partial_k4": "#5b9be6", "partial_k8": "#257de0", "full": "#0b3f80"}
NAME = {"frozen": "Frozen", "partial_k4": "Last 4 blocks", "partial_k8": "Last 8 blocks", "full": "Full FT",
        "lora": "LoRA r=8"}
plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    shutil.copy(OUT / f"{name}.pdf", OVL / f"{name}.pdf")
    plt.close(fig)


def runs():
    out = {}
    for p in sorted(LOGS.glob("*/runs/*/probs_test.csv")):
        out.setdefault(run_alias(p.parent.name), p.parent)
    return out


def run_alias(name):
    """Reported LoRA = adapter lr 5e-4 (3 seeds); the first LoRA run (encoder lr with decay) becomes 'loralrd'."""
    if name.startswith("lora_s"):
        return "loralrd_" + name[5:]
    return name.replace("lora5e4_", "lora_")


def diseases(path):
    return [c[6:] for c in pd.read_csv(path, nrows=0).columns if c.startswith("label_")]


def nice(d):
    return d.replace("_", " ")


# ============================================================================ F1b architecture
def box(ax, x, y, w, h, text, fc, ec="#555555", fs=7.5, bold=False, tc=INK, r=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#555555"))


def _clean_cxr():
    """A real test radiograph (cropped from the XAI figure) with the green expert box inpainted away."""
    from PIL import Image
    from scipy.ndimage import binary_dilation
    im = np.asarray(Image.open(OVL / "F5_xai_examples.png").convert("RGB").crop((26, 40, 357, 368))).astype(float)
    green = binary_dilation((im[..., 1] - im[..., 0] > 40), iterations=4)
    sm = np.where(green, np.nan, im[..., 0])
    for _ in range(12):
        m = np.isnan(sm)
        if not m.any():
            break
        pad = np.pad(sm, 1, constant_values=np.nan)
        nb = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
        cnt = (~np.isnan(nb)).sum(0)
        sm = np.where(m & (cnt > 0), np.nansum(nb, 0) / np.maximum(cnt, 1), sm)
    return np.where(green, sm, im[..., 0])


def fig_architecture():
    """Two-panel architecture figure, large bold text (readable at full text width)."""
    old = plt.rcParams["font.weight"]
    plt.rcParams["font.weight"] = "bold"
    F = 10.5  # base font size
    fig = plt.figure(figsize=(7.4, 5.6))
    # ------------------------------------------------------------------ A: forward pass
    ax = fig.add_axes([0, 0.47, 1, 0.53]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.0, 1.0, "A", fontsize=F + 4, va="top")
    ax.text(0.04, 0.99, "Forward pass", fontsize=F + 1, va="top", color=INK2)
    grey = _clean_cxr()
    iax = fig.add_axes([0.005, 0.47 + 0.53 * 0.22, 0.155, 0.155 * 7.4 / 5.6])
    iax.imshow(grey, cmap="gray", vmin=0, vmax=255)
    for k in range(1, 16):
        iax.axhline(k * grey.shape[0] / 16, color="white", lw=0.3, alpha=0.6)
        iax.axvline(k * grey.shape[1] / 16, color="white", lw=0.3, alpha=0.6)
    iax.set_xticks([]); iax.set_yticks([])
    ax.text(0.083, 0.10, "224$\\times$224\n16$\\times$16 patches", ha="center", va="center", fontsize=F - 1)

    # tokens
    tx, th = 0.205, 0.058
    arrow(ax, 0.165, 0.52, tx - 0.008, 0.52)
    spec = [("#3fb27f", 0), ("#b9b9b9", 1), ("#b9b9b9", 2), ("#b9b9b9", 3), ("#b9b9b9", 4),
            ("#7fb0ec", 5), ("#7fb0ec", 6), (None, 7), ("#7fb0ec", 8)]
    for c, i in spec:
        y = 0.86 - i * (th + 0.012)
        if c is None:
            ax.text(tx + 0.012, y + th / 2, "$\\vdots$", ha="center", va="center", fontsize=F)
        else:
            ax.add_patch(Rectangle((tx, y), 0.024, th, fc=c, ec="#555555", lw=0.7))
    ax.text(tx + 0.032, 0.86 + th / 2, "CLS", va="center", fontsize=F - 1)
    ax.text(tx + 0.032, 0.86 - 2.5 * (th + 0.012) + th / 2, "4 reg.", va="center", fontsize=F - 1)
    ax.text(tx + 0.032, 0.86 - 6.5 * (th + 0.012) + th / 2, "256\npatches", va="center", fontsize=F - 1)
    ax.text(tx + 0.045, 0.10, "261 tokens", ha="center", va="center", fontsize=F - 1)

    # encoder
    bx, bw, gap = 0.335, 0.019, 0.0045
    arrow(ax, 0.302, 0.52, bx - 0.006, 0.52)
    for k in range(12):
        x = bx + k * (bw + gap)
        ax.add_patch(FancyBboxPatch((x, 0.24), bw, 0.58, boxstyle="round,pad=0,rounding_size=0.005",
                                    fc="#dbe8fa", ec="#555555", lw=0.7))
        ax.text(x + bw / 2, 0.53, f"{k + 1}", ha="center", va="center", fontsize=F - 3, rotation=90)
    ex = bx + 12 * (bw + gap) - gap
    ax.text((bx + ex) / 2, 0.90, "DINOv2 ViT-B/14\n12 transformer blocks", ha="center", va="center", fontsize=F)
    ax.text((bx + ex) / 2, 0.10, "MHSA + MLP\nper block", ha="center", va="center", fontsize=F - 1, color=INK2)

    # pooling, head, output
    px = ex + 0.028
    arrow(ax, ex + 0.004, 0.52, px - 0.004, 0.52)
    box(ax, px, 0.33, 0.09, 0.38, "CLS $\\Vert$\nmean\n1536-d", "#fdebd9", fs=F - 1, bold=True)
    hx = px + 0.11
    arrow(ax, px + 0.092, 0.52, hx - 0.004, 0.52)
    box(ax, hx, 0.24, 0.105, 0.56, "MLP\nhead\n\n1536\n$\\to$ 512\n$\\to$ 14", "#fdebd9", fs=F - 1, bold=True)
    ox = hx + 0.125
    arrow(ax, hx + 0.107, 0.52, ox - 0.004, 0.52)
    box(ax, ox, 0.33, 0.10, 0.38, "14\nsigmoid\noutputs", "#e6f4ea", fs=F - 1, bold=True)

    # ------------------------------------------------------------------ B: trained components
    bxa = fig.add_axes([0, 0, 1, 0.44]); bxa.set_xlim(0, 1); bxa.set_ylim(0, 1); bxa.axis("off")
    bxa.text(0.0, 1.0, "B", fontsize=F + 4, va="top")
    bxa.text(0.04, 0.99, "Trained components per regime", fontsize=F + 1, va="top", color=INK2)
    rows = [("Frozen", [], False, "0.8 M"), ("LoRA r=8", [], True, "1.2 M"),
            ("Last 4 blocks", list(range(8, 12)), False, "29 M"), ("Last 8 blocks", list(range(4, 12)), False, "58 M"),
            ("Full FT", ["emb"] + list(range(12)), False, "87 M")]
    gx, cw, ch = 0.205, 0.046, 0.10
    for j, t in enumerate(["emb"] + [str(i + 1) for i in range(12)] + ["head"]):
        bxa.text(gx + j * cw + cw / 2, 0.80, t, ha="center", va="center", fontsize=F - 2, color=INK2)
    bxa.text(gx + 14 * cw + 0.055, 0.80, "params", ha="center", va="center", fontsize=F - 2, color=INK2)
    for i, (name, tr, lora, npar) in enumerate(rows):
        y = 0.63 - i * (ch + 0.02)
        bxa.text(gx - 0.012, y + ch / 2, name, ha="right", va="center", fontsize=F - 0.5)
        for j in range(14):
            key = "emb" if j == 0 else ("head" if j == 13 else j - 1)
            on = key == "head" or key in tr
            fc = ("#f8c9a8" if key == "head" else "#257de0") if on else "white"
            bxa.add_patch(Rectangle((gx + j * cw + 0.003, y), cw - 0.006, ch, fc=fc, ec="#8a8a8a", lw=0.6))
            if lora and 1 <= j <= 12:
                bxa.add_patch(Rectangle((gx + j * cw + 0.003, y), cw - 0.006, ch * 0.4, fc=ORANGE, ec="none"))
        bxa.text(gx + 14 * cw + 0.055, y + ch / 2, npar, ha="center", va="center", fontsize=F - 0.5)
    leg = [("#257de0", "trained encoder"), ("#f8c9a8", "trained head"), (ORANGE, "LoRA adapters"), ("white", "frozen")]
    for k, (fc, t) in enumerate(leg):
        xx = 0.205 + k * 0.19
        bxa.add_patch(Rectangle((xx, 0.0), 0.022, 0.065, fc=fc, ec="#8a8a8a", lw=0.6))
        bxa.text(xx + 0.03, 0.033, t, va="center", fontsize=F - 1.5)
    save(fig, "F1b_architecture")
    plt.rcParams["font.weight"] = old


def fig_pipeline():
    """Study pipeline (Figure 1): data -> model -> evaluation, large bold text, orthogonal connectors."""
    old = plt.rcParams["font.weight"]
    plt.rcParams["font.weight"] = "bold"
    F = 9.4
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.set_xlim(-0.02, 1.005); ax.set_ylim(0.03, 1); ax.axis("off")
    X = {"d": (0.0, 0.285), "m": (0.355, 0.29), "e": (0.715, 0.28)}
    for (x, w), t in zip(X.values(), ("DATA", "MODEL", "EVALUATION")):
        ax.text(x + w / 2, 0.99, t, ha="center", va="top", fontsize=F + 1.5, color=INK2)
    H, G, TOP = 0.165, 0.045, 0.915
    yrow = [TOP - (i + 1) * H - i * G for i in range(4)]

    def put(col, i, text, fc):
        x, w = X[col]
        box(ax, x, yrow[i], w, H, text, fc, fs=F - 0.5, bold=True, r=0.015)

    put("d", 0, "NIH ChestX-ray14\n112,120 images\n14 findings", "#e3eefc")
    x, w = X["d"]
    box(ax, x, yrow[1], w, H, "Official split\ntrain 78,184\nval 8,340\ntest 25,596", "#e3eefc", fs=F - 1.3, bold=True,
        r=0.015)
    put("d", 2, "984 expert boxes\n8 findings, test set\n(XAI audit only)", "#e3eefc")
    box(ax, x, yrow[3], w, H, "External tests\nCheXpert (720)\nVinDr-CXR (15,000)", "#e3eefc", fs=F - 1.3, bold=True,
        r=0.015)
    put("m", 0, "DINOv2 ViT-B/14\n+ 4 registers\n224 x 224 input", "#fdebd9")
    put("m", 1, "5 adaptation depths\nfrozen, LoRA, last 4,\nlast 8, full; 3 seeds", "#fdebd9")
    put("m", 2, "MLP head on\n[CLS | mean patch]\n14 sigmoid outputs", "#fdebd9")
    x3, w3 = X["m"]
    box(ax, x3, yrow[3], w3, H, "Baselines: LR, XGBoost\nRAD-DINO, DINOv3,\nBiomedCLIP; fusion", "#eeeeee", fs=F - 1.3,
        bold=True, r=0.015)
    def pute(i, text):
        x, w = X["e"]
        box(ax, x, yrow[i], w, H, text, "#e6f4ea", fs=F - 1.3, bold=True, r=0.015)
    pute(0, "Discrimination\nAUROC, AUPRC,\nbootstrap, TOST")
    pute(1, "Calibration\nalert burden,\ndecision curves")
    pute(2, "Explainability\n5 methods vs boxes,\nsanity check")
    pute(3, "Robustness\nsubgroups, drains,\nexternal test")
    c = lambda i: yrow[i] + H / 2  # noqa: E731
    line = dict(color="#555555", lw=1.1, solid_capstyle="butt")
    # vertical flow inside DATA and MODEL columns
    for col in ("d", "m"):
        x, w = X[col]
        for i in range(2):
            arrow(ax, x + w / 2, yrow[i], x + w / 2, yrow[i + 1] + H)
    # split -> depths and split -> baselines through a bus at x = 0.32
    bx1 = 0.32
    ax.plot([X["d"][0] + X["d"][1], bx1], [c(1), c(1)], **line)
    ax.plot([bx1, bx1], [c(1), c(3)], **line)
    arrow(ax, bx1, c(1), X["m"][0] - 0.002, c(1))
    arrow(ax, bx1, c(3), X["m"][0] - 0.002, c(3))
    # head + baselines -> all evaluations through a bus at x = 0.68
    bx2 = 0.68
    xm = X["m"][0] + X["m"][1]
    ax.plot([xm, bx2], [c(2), c(2)], **line)
    ax.plot([xm, bx2], [c(3), c(3)], **line)
    ax.plot([bx2, bx2], [c(0), c(3)], **line)
    for i in range(4):
        arrow(ax, bx2, c(i), X["e"][0] - 0.002, c(i))
    # expert boxes -> explainability: dashed route below the model column
    dl = dict(color="#8a8a8a", lw=1.0, ls=(0, (3, 2)))
    da = dict(arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#8a8a8a", ls="--")
    # external tests -> robustness (inference only)
    yb = yrow[3] - 0.03
    xc = X["d"][0] + X["d"][1] / 2
    ax.plot([xc, xc], [yrow[3], yb], **dl)
    ax.plot([xc, 0.695], [yb, yb], **dl)
    ax.plot([0.695, 0.695], [yb, c(3) - 0.035], **dl)
    ax.add_patch(FancyArrowPatch((0.695, c(3) - 0.035), (X["e"][0] - 0.002, c(3) - 0.035), **da))
    # expert boxes -> explainability: route along the left margin and below everything
    yb2 = yb - 0.035
    xl = X["d"][0] - 0.012
    ax.plot([X["d"][0], xl], [c(2), c(2)], **dl)
    ax.plot([xl, xl], [c(2), yb2], **dl)
    ax.plot([xl, 0.706], [yb2, yb2], **dl)
    ax.plot([0.706, 0.706], [yb2, c(2) - 0.035], **dl)
    ax.add_patch(FancyArrowPatch((0.706, c(2) - 0.035), (X["e"][0] - 0.002, c(2) - 0.035), **da))
    save(fig, "F1_pipeline")
    plt.rcParams["font.weight"] = old


def fig_xai_best():
    """Figure 11: best-localised test case per finding (rule in caption), input / Chefer / Grad-CAM."""
    import pickle
    from matplotlib.patches import Rectangle as R
    d = pickle.load(open(ROOT / "_kaggle_logs" / "05b-xai-best" / "xai_best_maps.pkl", "rb"))
    prev = {"Atelectasis": .128, "Cardiomegaly": .042, "Effusion": .182, "Infiltration": .239, "Mass": .068,
            "Nodule": .063, "Pneumonia": .022, "Pneumothorax": .104}
    import sys as _s
    _s.path.insert(0, str(ROOT))
    from clearv2.xai import box_metrics
    best = {}
    for k, v in d.items():
        m = {me: box_metrics(v[me], tuple(v["box"]), 224, (224, 224)) for me in ("chefer", "gradcam")}
        if not (m["chefer"]["hit"] and m["gradcam"]["hit"]) or v["prob"] < prev[v["label"]]:
            continue
        sc = m["chefer"]["energy_in_box"] + m["gradcam"]["energy_in_box"]
        if v["label"] not in best or sc > best[v["label"]][0]:
            best[v["label"]] = (sc, k)
    labs = list(prev)
    old = plt.rcParams["font.weight"]
    plt.rcParams["font.weight"] = "bold"
    import torch
    import torch.nn.functional as Fnn
    fig, axes = plt.subplots(3, 8, figsize=(7.4, 3.25), gridspec_kw=dict(wspace=0.04, hspace=0.02))
    for c, lab in enumerate(labs):
        v = d[best[lab][1]]
        x0, y0, w, h = v["box"]
        for r, meth in enumerate([None, "chefer", "gradcam"]):
            a = axes[r, c]
            a.imshow(v["x"], cmap="gray")
            if meth:
                up = Fnn.interpolate(torch.tensor(v[meth])[None, None].float(), size=(224, 224), mode="bilinear")[0, 0]
                a.imshow(up, cmap="jet", alpha=0.42)
            a.add_patch(R((x0, y0), w, h, fill=False, ec="#39ff14", lw=1.3))
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        axes[0, c].set_title(f"{lab}\np = {v['prob']:.2f}", fontsize=7.5, pad=3, fontweight="bold")
    for r, t in enumerate(["Input", "Chefer", "Grad-CAM"]):
        axes[r, 0].set_ylabel(t, fontsize=8.5, fontweight="bold")
    save(fig, "F5_xai_examples")
    plt.rcParams["font.weight"] = old
    return {l: d[best[l][1]]["image"] for l in labs}


def fig_sanity():
    """Cascading model-parameter randomisation (Adebayo et al. 2018) for Chefer and Grad-CAM."""
    d = pd.read_csv(ROOT / "_kaggle_logs" / "07-external-sanity" / "xai_sanity.csv")
    order = list(dict.fromkeys(d.level))
    g = d.groupby(["level", "method"]).agg(rho=("spearman", "mean"), rho_se=("spearman", "sem"),
                                           hit=("hit", "mean")).reset_index()
    rnd = pd.read_csv(ROOT / "_kaggle_logs" / "05-xai-boxes" / "xai_boxes_all.csv")
    rnd = rnd[(rnd.run == "full_s0") & (rnd.method == "random")].hit.mean()
    lab = ["orig.", "head"] + [str(12 - i) for i in range(12)] + ["embed"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.7))
    for meth, col, name in (("chefer", "#0b3f80", "Chefer"), ("gradcam", ORANGE, "Grad-CAM")):
        q = g[g.method == meth].set_index("level").loc[order]
        x = np.arange(len(order))
        axes[0].plot(x, q.rho, "-o", color=col, ms=3.5, lw=1.6, label=name)
        axes[0].fill_between(x, q.rho - 1.96 * q.rho_se, q.rho + 1.96 * q.rho_se, color=col, alpha=.15, lw=0)
        axes[1].plot(x, q.hit, "-o", color=col, ms=3.5, lw=1.6, label=name)
    axes[1].axhline(rnd, color="#8a8a8a", ls="--", lw=1)
    axes[1].text(len(order) - 1, rnd + 0.015, "random map", ha="right", fontsize=7, color=INK2)
    for a, t in zip(axes, ("|Spearman| with original map", "Box hit rate")):
        a.set_xticks(np.arange(len(order))); a.set_xticklabels(lab, fontsize=6.5, rotation=90)
        a.set_ylabel(t); a.set_ylim(0, 1.05 if a is axes[0] else 0.7)
        a.set_xlabel("Randomised down to (cumulative, top to bottom)")
        a.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("A", loc="left", fontweight="bold"); axes[1].set_title("B", loc="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "F14_xai_sanity")


def fig_external():
    """Per-finding AUROC of the full fine-tuning ensemble: NIH test (NLP labels) vs CheXpert and VinDr-CXR (radiologists)."""
    t = pd.read_csv(ROOT / "paper" / "tables" / "T11_external.csv")
    t = t[t.regime == "full"]
    fnd = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Infiltration", "Nodule/Mass",
           "Pleural_Thickening", "Pneumonia", "Pneumothorax", "Fibrosis"]
    nih = t.groupby("finding").auroc_nih.first()
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    x = np.arange(len(fnd))
    ax.scatter(x, [nih.get(f, np.nan) for f in fnd], marker="s", s=34, color="#8a8a8a", label="NIH test (NLP labels)", zorder=3)
    for ds, col, dx, mk in (("CheXpert", "#257de0", -0.13, "o"), ("VinDr-CXR", ORANGE, 0.13, "D")):
        q = t[t.dataset == ds].set_index("finding")
        xs = [i + dx for i, f in enumerate(fnd) if f in q.index]
        ys = [q.loc[f, "auroc_ext"] for f in fnd if f in q.index]
        lo = [q.loc[f, "auroc_ext"] - q.loc[f, "lo"] for f in fnd if f in q.index]
        hi = [q.loc[f, "hi"] - q.loc[f, "auroc_ext"] for f in fnd if f in q.index]
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, ms=5, color=col, ecolor=col, elinewidth=1, capsize=2,
                    label=f"{ds} (radiologists)", zorder=4)
    ax.set_xticks(x); ax.set_xticklabels([f.replace("_", " ") for f in fnd], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("AUROC"); ax.set_ylim(0.6, 1.0)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "F13_external")


def fig_fusion():
    """Figure 15: (A) frozen encoders and DINOv2+RAD-DINO fusion; (B) macro AUROC vs late-fusion weight on DINOv2."""
    T = ROOT / "paper" / "tables"
    t = pd.read_csv(T / "T12_encoders_fusion.csv")
    cv = pd.read_csv(T / "T12d_fusion_weight_curves.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.05, 1]})
    lab = {"DINOv2 frozen": "DINOv2", "DINOv3 frozen": "DINOv3", "BiomedCLIP frozen": "BiomedCLIP",
           "RAD-DINO frozen": "RAD-DINO", "Feature fusion DINOv2+RAD-DINO (frozen)": "Feature fusion",
           "Late fusion DINOv2 frozen + RAD-DINO frozen": "Late fusion"}
    q = t[t.model.isin(lab)].reset_index(drop=True)
    y = np.arange(len(q))[::-1]
    col = ["#8a8a8a" if "fusion" not in m.lower() else ORANGE for m in q.model]
    a.errorbar(q.auroc, y, xerr=[q.auroc - q.lo, q.hi - q.auroc], fmt="none", ecolor="#555555", elinewidth=1, capsize=2)
    a.scatter(q.auroc, y, c=col, s=36, zorder=3)
    for yi, v, h in zip(y, q.auroc, q.hi):
        a.text(h + 0.002, yi, f"{v:.3f}", va="center", fontsize=8)
    a.set_yticks(y); a.set_yticklabels([lab[m] for m in q.model], fontsize=8.5)
    a.set_xlabel("Macro AUROC (NIH test)"); a.set_xlim(0.74, 0.84)
    a.set_title("A  Frozen encoders", loc="left", fontsize=9.5, fontweight="bold")
    a.grid(axis="x", color="#e5e5e5", lw=0.8); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    for pair, c, nm in (("frozen", "#a9c9f2", "DINOv2 frozen"), ("partial_k8_s0", "#257de0", "DINOv2 last 8"),
                        ("full_s0", "#0b3f80", "DINOv2 full")):
        d = cv[cv.pair == pair]
        b.plot(d.w, d.test, color=c, lw=2, label=nm)
        w = d.w.iloc[int(np.argmax(d.val.to_numpy()))]
        b.scatter([w], [d.test[d.w == w].iloc[0]], color=c, edgecolor="black", s=36, zorder=4)
    b.set_xlabel("Weight $w$ on DINOv2 (0 = RAD-DINO only)"); b.set_ylabel("Macro AUROC (NIH test)")
    b.set_title("B  Late fusion with frozen RAD-DINO", loc="left", fontsize=9.5, fontweight="bold")
    b.grid(color="#e5e5e5", lw=0.8); b.set_axisbelow(True); b.spines[["top", "right"]].set_visible(False)
    b.legend(frameon=False, fontsize=8, loc="lower center")
    fig.tight_layout()
    save(fig, "F15_fusion")


# ============================================================================ F7 ROC per finding
def fig_roc_grid(R):
    show = ["frozen_s0", "partial_k4_s0", "full_s0"]
    data = {r: pd.read_csv(R[r] / "probs_test.csv") for r in show}
    D = diseases(R["full_s0"] / "probs_test.csv")
    fig, axes = plt.subplots(2, 7, figsize=(7.4, 2.9), sharex=True, sharey=True)
    order = sorted(D, key=lambda d: -roc_auc_score(data["full_s0"][f"label_{d}"], data["full_s0"][f"prob_{d}"]))
    for ax, d in zip(axes.ravel(), order):
        ax.plot([0, 1], [0, 1], color=GRID, lw=0.8, ls="--")
        for r in show:
            cfg = r.rsplit("_s", 1)[0]
            y, p = data[r][f"label_{d}"].to_numpy(), data[r][f"prob_{d}"].to_numpy()
            f, t, _ = roc_curve(y, p)
            ax.plot(f, t, color=DEPTH[cfg], lw=1.3 if cfg == "full" else 1.0)
        auc_full = roc_auc_score(data["full_s0"][f"label_{d}"], data["full_s0"][f"prob_{d}"])
        ax.set_title(nice(d), fontsize=7.2, pad=2)
        ax.text(0.97, 0.05, f"{auc_full:.3f}", ha="right", fontsize=6.8, color=DEPTH["full"], fontweight="bold")
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=6.5)
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("1 $-$ specificity", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Sensitivity", fontsize=7)
    hs = [plt.Line2D([], [], color=DEPTH[c], lw=1.5) for c in ("frozen", "partial_k4", "full")]
    fig.legend(hs, ["Frozen", "Last 4 blocks", "Full fine-tuning (AUROC shown)"], loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(w_pad=0.3, h_pad=0.6)
    save(fig, "F7_roc_per_finding")


# ============================================================================ F8 PR curves per finding
def fig_pr_grid(R):
    df = pd.read_csv(R["full_s0"] / "probs_test.csv")
    D = diseases(R["full_s0"] / "probs_test.csv")
    fro = pd.read_csv(R["frozen_s0"] / "probs_test.csv")
    fig, axes = plt.subplots(2, 7, figsize=(7.4, 3.3), sharex=True, sharey=True)
    order = sorted(D, key=lambda d: -df[f"label_{d}"].mean())
    for ax, d in zip(axes.ravel(), order):
        prev = df[f"label_{d}"].mean()
        ax.axhline(prev, color=INK2, lw=0.8, ls=":")
        for src, c in ((fro, DEPTH["frozen"]), (df, DEPTH["full"])):
            pr, rc, _ = precision_recall_curve(src[f"label_{d}"], src[f"prob_{d}"])
            ax.plot(rc, pr, color=c, lw=1.1)
        ax.set_title(f"{nice(d)}\n({100 * prev:.1f}% prevalence)", fontsize=6.6, pad=2)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=6.5)
        ax.set_ylim(0, 1); ax.set_xlim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel("Recall", fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Precision", fontsize=7)
    hs = [plt.Line2D([], [], color=DEPTH["frozen"], lw=1.5), plt.Line2D([], [], color=DEPTH["full"], lw=1.5),
          plt.Line2D([], [], color=INK2, lw=1, ls=":")]
    fig.legend(hs, ["Frozen", "Full fine-tuning", "Prevalence (chance level)"], loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(w_pad=0.3, h_pad=0.6)
    save(fig, "F8_pr_per_finding")


# ============================================================================ F9 training curves
def fig_training(R):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.6))
    for cfg in ("partial_k4", "partial_k8", "full", "lora"):
        for s in (0, 1, 2):
            r = f"{cfg}_s{s}"
            if r not in R or not (R[r] / "history.csv").exists():
                continue
            h = pd.read_csv(R[r] / "history.csv")
            c = ORANGE if cfg == "lora" else DEPTH[cfg]
            lab = NAME[cfg] if s == 0 else None
            a1.plot(h.epoch, h.val_macro_auroc, color=c, lw=1.2 if s == 0 else 0.8, alpha=1 if s == 0 else 0.55,
                    label=lab, marker="o" if s == 0 else None, ms=2.5)
            b = h.val_macro_auroc.idxmax()
            a1.plot(h.epoch[b], h.val_macro_auroc[b], marker="*", color=c, ms=7 if s == 0 else 5,
                    mec="white", mew=0.5)
            a2.plot(h.minutes, h.val_macro_auroc, color=c, lw=1.2 if s == 0 else 0.8, alpha=1 if s == 0 else 0.55)
    a1.set_xlabel("Epoch"); a1.set_ylabel("Validation macro AUROC")
    a1.set_xticks(range(1, 16, 2)); a1.legend(frameon=False, loc="lower right")
    a1.set_title("Learning curves (star = restored checkpoint)", loc="left")
    a2.set_xlabel("Wall-clock training time (min, 2$\\times$T4)"); a2.set_ylabel("Validation macro AUROC")
    a2.set_title("Same curves against compute", loc="left")
    for a in (a1, a2):
        a.set_ylim(0.77, a.get_ylim()[1])
    fig.tight_layout()
    save(fig, "F9_training_curves")


# ============================================================================ F10 per-finding AUROC by depth
def fig_per_finding_depth(R):
    D = diseases(R["full_s0"] / "probs_test.csv")
    rows = []
    for cfg in ("frozen", "partial_k4", "partial_k8", "full"):
        for s in (0, 1, 2):
            r = f"{cfg}_s{s}"
            if r not in R:
                continue
            df = pd.read_csv(R[r] / "probs_test.csv")
            for d in D:
                rows.append({"cfg": cfg, "seed": s, "d": d, "auc": roc_auc_score(df[f"label_{d}"], df[f"prob_{d}"])})
    t = pd.DataFrame(rows).groupby(["cfg", "d"]).auc.agg(["mean", "std"]).reset_index()
    order = t[t.cfg == "full"].sort_values("mean").d.tolist()
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(order))
    fz = t[t.cfg == "frozen"].set_index("d").loc[order, "mean"].to_numpy()
    fu = t[t.cfg == "full"].set_index("d").loc[order, "mean"].to_numpy()
    ax.hlines(y, fz, fu, color=GRID, lw=3, zorder=1)
    for k, cfg in enumerate(("frozen", "partial_k4", "partial_k8", "full")):
        v = t[t.cfg == cfg].set_index("d").loc[order]
        ax.errorbar(v["mean"], y + (k - 1.5) * 0.09, xerr=v["std"], fmt="o", color=DEPTH[cfg], ms=4.5,
                    mec="white", mew=0.6, elinewidth=0.8, capsize=0, label=NAME[cfg], zorder=3)
    hi = (t.assign(h=t["mean"] + t["std"].fillna(0)).groupby("d").h.max()).loc[order].to_numpy()
    for yi, a, b, h in zip(y, fz, fu, hi):
        ax.text(h + 0.005, yi, f"{b - a:+.3f}", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([nice(d) for d in order])
    ax.set_xlabel("Test AUROC (mean $\\pm$ SD over 3 seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, 1.09))
    fig.tight_layout()
    save(fig, "F10_per_finding_depth")


# ============================================================================ F11 alert burden per finding
def fig_alerts():
    op = pd.read_csv(LOGS / "04-evaluation-xai" / "operating_points.csv")
    if "run" in op.columns:
        op = op[op.run.str.startswith("full_s0")]
    cases = op.groupby("disease").cases_per_1000.first()
    order = cases.sort_values().index.tolist()
    rules = [("f1", "max F1", "#a9c9f2"), ("youden", "Youden J", "#257de0"), ("sens90", "sens. $\\geq$ 0.90", "#0b3f80")]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(order))
    ax.barh(y, cases.loc[order], height=0.75, color="#e6e6e6", label="True cases", zorder=1)
    for k, (key, lab, c) in enumerate(rules):
        sub = op[op.rule == key].set_index("disease").loc[order]
        ax.plot(sub.alerts_per_1000, y, "o", color=c, ms=4.5, mec="white", mew=0.6, label=f"Alerts ({lab})", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([nice(d) for d in order])
    ax.set_xlabel("Per 1,000 test images")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.45, 1.10))
    fig.tight_layout()
    save(fig, "F11_alert_burden")


def main():
    OUT.mkdir(parents=True, exist_ok=True); OVL.mkdir(parents=True, exist_ok=True)
    R = runs()
    fig_pipeline()
    fig_architecture()
    fig_roc_grid(R)
    fig_pr_grid(R)
    fig_training(R)
    fig_per_finding_depth(R)
    fig_alerts()
    print("ok")


if __name__ == "__main__":
    main()
