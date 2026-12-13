"""External testing (inference only) of the NIH-trained models on CheXpert (test+valid, radiologist labels)
and VinDr-CXR (15,000 training images, 3 radiologists; positive = majority >= 2 of 3, sensitivity: any reader).

Outputs: paper/tables/T11_external.csv (per finding), T11b_external_macro.csv (per regime), figure F13_external.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clearv2.data import DISEASES  # noqa: E402

E = ROOT / "_kaggle_logs" / "07-external-sanity"
LOGS = ROOT / "_kaggle_logs"
REGIMES = {"partial_k4": [f"partial_k4_s{s}" for s in range(3)], "partial_k8": [f"partial_k8_s{s}" for s in range(3)],
           "full": [f"full_s{s}" for s in range(3)]}
lora = sorted(p.stem.split("__")[1] for p in (E / "ext").glob("vindr__lora5e4_s*.npy")) or ["lora1e3_s0"]
REGIMES = {"lora": lora, **REGIMES}
sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
J = {d: i for i, d in enumerate(DISEASES)}


def score(p, finding):
    if finding == "Nodule/Mass":
        return np.maximum(p[:, J["Nodule"]], p[:, J["Mass"]])
    return p[:, J[finding]]


def load_probs(ds, runs):
    return np.mean([sig(np.load(E / "ext" / f"{ds}__{r}.npy")) for r in runs], 0)


# ---------------------------------------------------------------- labels
cx = pd.read_csv(E / "ext_chexpert_meta.csv")
cx["patient"] = cx.Path.str.extract(r"(patient\d+)")[0]
CX_MAP = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation", "Edema": "Edema",
          "Effusion": "Pleural Effusion", "Pneumonia": "Pneumonia", "Pneumothorax": "Pneumothorax", "Nodule/Mass": "Lung Lesion"}
ycx = {f: (cx[c].fillna(0).to_numpy() > 0.5).astype(int) for f, c in CX_MAP.items()}

vm = pd.read_csv(E / "ext_vindr_meta.csv")
vl = pd.read_csv(E / "ext_vindr_labels.csv")
VD_MAP = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly", "Consolidation": "Consolidation",
          "Effusion": "Pleural effusion", "Infiltration": "Infiltration", "Nodule/Mass": "Nodule/Mass",
          "Pleural_Thickening": "Pleural thickening", "Pneumothorax": "Pneumothorax", "Fibrosis": "Pulmonary fibrosis"}
cnt = vl.drop_duplicates(["image_id", "rad_id", "class_name"]).groupby(["image_id", "class_name"]).rad_id.nunique().unstack(fill_value=0)
cnt = cnt.reindex(vm.image_id).fillna(0)
yvd = {f: (cnt[c].to_numpy() >= 2).astype(int) for f, c in VD_MAP.items()}
yvd_any = {f: (cnt[c].to_numpy() >= 1).astype(int) for f, c in VD_MAP.items()}

# ---------------------------------------------------------------- internal reference (NIH test, same mapping)
def nih_probs(runs):
    P = [pd.read_csv(next(LOGS.glob(f"*/runs/{r}/probs_test.csv"))) for r in runs]
    p = np.mean([d[[f"prob_{x}" for x in DISEASES]].to_numpy() for d in P], 0)
    y = P[0][[f"label_{x}" for x in DISEASES]].to_numpy()
    return p, y


def nih_label(y, f):
    return np.maximum(y[:, J["Nodule"]], y[:, J["Mass"]]) if f == "Nodule/Mass" else y[:, J[f]]


def boot_ci(y, s, groups=None, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(y))
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ug))]
    v = []
    for _ in range(B):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ug), len(ug))])
        if 0 < y[idx].sum() < len(idx):
            v.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(v, [2.5, 97.5])


rows, macro = [], []
for reg, runs in REGIMES.items():
    pn, yn = nih_probs(runs)
    for ds, labs, P, grp in (("CheXpert", ycx, load_probs("chexpert", runs), cx.patient.to_numpy()),
                             ("VinDr-CXR", yvd, load_probs("vindr", runs), None)):
        au_ext, au_int = [], []
        for f, y in labs.items():
            npos = int(y.sum())
            if npos < 5:
                continue
            s = score(P, f)
            a = roc_auc_score(y, s)
            ai = roc_auc_score(nih_label(yn, f), score(pn, f))
            r = {"regime": reg, "dataset": ds, "finding": f, "n": len(y), "n_pos": npos, "auroc_ext": a,
                 "auprc_ext": average_precision_score(y, s), "prevalence": y.mean(), "auroc_nih": ai}
            if reg == "full":
                r["lo"], r["hi"] = boot_ci(y, s, grp)
                if ds == "VinDr-CXR":
                    r["auroc_any_reader"] = roc_auc_score(yvd_any[f], s)
            rows.append(r)
            au_ext.append(a); au_int.append(ai)
        macro.append({"regime": reg, "dataset": ds, "n_findings": len(au_ext), "macro_auroc_ext": np.mean(au_ext),
                      "macro_auroc_nih_same_findings": np.mean(au_int)})
t = pd.DataFrame(rows); m = pd.DataFrame(macro)
out = ROOT / "paper" / "tables"
t.to_csv(out / "T11_external.csv", index=False); m.to_csv(out / "T11b_external_macro.csv", index=False)
pd.set_option("display.width", 200)
print(m.round(3).to_string(index=False))
print(t[t.regime == "full"].round(3).to_string(index=False))
