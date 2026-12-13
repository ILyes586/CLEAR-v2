"""Évaluation rigoureuse : AUROC/AP, IC bootstrap patient, comparaisons appariées, calibration, seuils, sous-groupes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

META_COLS = ["image", "patient", "age", "sex", "view", "followup"]


# ----------------------------------------------------------------------------- fichiers de probabilités
def save_probs(path, meta: pd.DataFrame, labels: np.ndarray, logits: np.ndarray, diseases: list[str]) -> pd.DataFrame:
    df = meta[META_COLS].reset_index(drop=True).copy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    for j, d in enumerate(diseases):
        df[f"label_{d}"] = labels[:, j].astype(np.uint8)
    for j, d in enumerate(diseases):
        df[f"logit_{d}"] = logits[:, j]
    for j, d in enumerate(diseases):
        df[f"prob_{d}"] = probs[:, j]
    df.to_csv(path, index=False, float_format="%.7g")
    return df


def load_probs(path, diseases: list[str]):
    df = pd.read_csv(path)
    y = df[[f"label_{d}" for d in diseases]].to_numpy()
    z = df[[f"logit_{d}" for d in diseases]].to_numpy()
    p = df[[f"prob_{d}" for d in diseases]].to_numpy()
    return df, y, z, p


# ----------------------------------------------------------------------------- métriques de base
def _safe(fn, y, s):
    return float(fn(y, s)) if 0 < y.sum() < len(y) else np.nan


def per_class(y: np.ndarray, p: np.ndarray, diseases: list[str]) -> pd.DataFrame:
    rows = []
    for j, d in enumerate(diseases):
        rows.append({"disease": d, "n_pos": int(y[:, j].sum()), "prevalence": float(y[:, j].mean()),
                     "auroc": _safe(roc_auc_score, y[:, j], p[:, j]),
                     "auprc": _safe(average_precision_score, y[:, j], p[:, j])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- bootstrap par patient
def _patient_groups(patients: np.ndarray):
    _, inv = np.unique(patients, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    counts = np.bincount(inv)
    return np.split(order, np.cumsum(counts)[:-1])


def bootstrap_ci(y, p, patients, diseases, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """IC 95 % par rééchantillonnage des PATIENTS (pas des images) : AUROC et AUPRC par classe + macro."""
    groups = _patient_groups(np.asarray(patients))
    rng = np.random.default_rng(seed)
    C = len(diseases)
    au = np.full((n_boot, C), np.nan)
    ap = np.full((n_boot, C), np.nan)
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for j in range(C):
            au[b, j] = _safe(roc_auc_score, y[idx, j], p[idx, j])
            ap[b, j] = _safe(average_precision_score, y[idx, j], p[idx, j])
    base = per_class(y, p, diseases)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    base["auroc_lo"], base["auroc_hi"] = np.nanpercentile(au, lo, 0), np.nanpercentile(au, hi, 0)
    base["auprc_lo"], base["auprc_hi"] = np.nanpercentile(ap, lo, 0), np.nanpercentile(ap, hi, 0)
    macro = {"disease": "MACRO", "n_pos": int(y.sum()), "prevalence": np.nan,
             "auroc": base["auroc"].mean(), "auprc": base["auprc"].mean(),
             "auroc_lo": np.nanpercentile(np.nanmean(au, 1), lo), "auroc_hi": np.nanpercentile(np.nanmean(au, 1), hi),
             "auprc_lo": np.nanpercentile(np.nanmean(ap, 1), lo), "auprc_hi": np.nanpercentile(np.nanmean(ap, 1), hi)}
    return pd.concat([base, pd.DataFrame([macro])], ignore_index=True)


def paired_bootstrap(y, p1, p2, patients, diseases, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Différence d'AUROC (modèle 1 − modèle 2) sur les MÊMES images, IC et p-value bilatérale ; Holm sur 14 classes."""
    groups = _patient_groups(np.asarray(patients))
    rng = np.random.default_rng(seed)
    C = len(diseases)
    diff = np.full((n_boot, C), np.nan)
    for b in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for j in range(C):
            diff[b, j] = _safe(roc_auc_score, y[idx, j], p1[idx, j]) - _safe(roc_auc_score, y[idx, j], p2[idx, j])
    rows = []
    for j, d in enumerate(diseases):
        obs = _safe(roc_auc_score, y[:, j], p1[:, j]) - _safe(roc_auc_score, y[:, j], p2[:, j])
        dj = diff[:, j][~np.isnan(diff[:, j])]
        pval = min(1.0, 2 * min((dj <= 0).mean(), (dj >= 0).mean())) if len(dj) else np.nan
        rows.append({"disease": d, "delta_auroc": obs, "lo": np.percentile(dj, 2.5), "hi": np.percentile(dj, 97.5), "p": pval})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    m = np.nanmean(diff, 1)
    macro_obs = out["delta_auroc"].mean()
    out.loc[len(out)] = {"disease": "MACRO", "delta_auroc": macro_obs, "lo": np.percentile(m, 2.5), "hi": np.percentile(m, 97.5),
                         "p": min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())), "p_holm": np.nan}
    return out


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ----------------------------------------------------------------------------- calibration
def fit_temperature(z_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Une température par classe, ajustée sur la validation (minimise la log-loss)."""
    from scipy.optimize import minimize_scalar
    T = np.ones(z_val.shape[1])
    for j in range(z_val.shape[1]):
        z, y = z_val[:, j], y_val[:, j]

        def nll(logt, z=z, y=y):
            s = z / np.exp(logt)
            return np.mean(np.logaddexp(0, s) - y * s)

        T[j] = float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))
    return T


def apply_temperature(z: np.ndarray, T: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z / T))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """ECE à classes d'effectif égal (plus fiable que les classes de largeur égale quand p est petit)."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)) / len(p))


def calibration_table(y, p_raw, p_cal, diseases) -> pd.DataFrame:
    rows = []
    for j, d in enumerate(diseases):
        rows.append({"disease": d, "ece_raw": ece(y[:, j], p_raw[:, j]), "ece_cal": ece(y[:, j], p_cal[:, j]),
                     "brier_raw": float(np.mean((p_raw[:, j] - y[:, j]) ** 2)),
                     "brier_cal": float(np.mean((p_cal[:, j] - y[:, j]) ** 2))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- seuils et charge d'alertes
def choose_thresholds(y_val, p_val, diseases, target_sens: float = 0.90) -> pd.DataFrame:
    rows = []
    for j, d in enumerate(diseases):
        y, p = y_val[:, j], p_val[:, j]
        fpr, tpr, thr = roc_curve(y, p)
        youden = thr[np.argmax(tpr - fpr)]
        ok = np.where(tpr >= target_sens)[0]
        sens = thr[ok[0]] if len(ok) else thr[-1]
        cand = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 300)))
        f1s = []
        for t in cand:
            pred = p >= t
            tp = (pred & (y == 1)).sum()
            f1s.append(2 * tp / max(pred.sum() + y.sum(), 1))
        rows.append({"disease": d, "youden": float(min(youden, 1.0)), "f1": float(cand[int(np.argmax(f1s))]),
                     f"sens{int(target_sens * 100)}": float(min(sens, 1.0))})
    return pd.DataFrame(rows)


def operating_table(y, p, thresholds: pd.DataFrame, diseases, rule: str) -> pd.DataFrame:
    rows = []
    for j, d in enumerate(diseases):
        t = float(thresholds.loc[thresholds["disease"] == d, rule].iloc[0])
        pred = p[:, j] >= t
        yy = y[:, j] == 1
        tp, fp = int((pred & yy).sum()), int((pred & ~yy).sum())
        fn, tn = int((~pred & yy).sum()), int((~pred & ~yy).sum())
        rows.append({"disease": d, "rule": rule, "threshold": t,
                     "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
                     "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                     "alerts_per_1000": 1000 * pred.mean(), "cases_per_1000": 1000 * yy.mean()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- sous-groupes (équité)
def subgroup_table(meta: pd.DataFrame, y, p, diseases) -> pd.DataFrame:
    age_bin = pd.cut(meta["age"], [0, 40, 65, 101], right=False, labels=["<40", "40-64", ">=65"])
    groups = {"sex": meta["sex"], "age": age_bin.astype(str), "view": meta["view"]}
    rows = []
    for gname, gser in groups.items():
        for val in sorted(gser.dropna().unique()):
            m = (gser == val).to_numpy()
            if m.sum() < 50 or val == "nan":
                continue
            pc = per_class(y[m], p[m], diseases)
            rows.append({"group": gname, "value": val, "n_images": int(m.sum()),
                         "macro_auroc": pc["auroc"].mean(), "macro_auprc": pc["auprc"].mean()})
    return pd.DataFrame(rows)
