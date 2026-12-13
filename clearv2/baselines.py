"""Baselines classiques sur les MÊMES représentations gelées : régression logistique et XGBoost."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def _auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else -1.0


def logistic_regression(Xtr, ytr, Xva, yva, Xte, Cs=(0.01, 0.1, 1.0), seed=0, max_iter=500):
    """Régression logistique L2 one-vs-rest (même objectif que sklearn : C·Σ logloss + ½‖w‖²), résolue par
    L-BFGS en pleine batch sur GPU pour les 14 classes à la fois. C choisi par classe sur la validation."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=dev)
    Xtr_, Xva_, Xte_ = T(Xtr), T(Xva), T(Xte)
    Y = torch.tensor(ytr, dtype=torch.float32, device=dev)
    n, k = Y.shape
    zva, zte = np.zeros((len(Xva), k)), np.zeros((len(Xte), k))
    best_auc, chosen = np.full(k, -np.inf), [None] * k
    for C in Cs:
        W = torch.zeros(Xtr_.shape[1], k, device=dev, requires_grad=True)
        b = torch.zeros(k, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-6, tolerance_change=1e-9)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr_ @ W + b, Y, reduction="sum") \
                + 0.5 / C * (W ** 2).sum()
            loss = loss / n
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            sva, ste = (Xva_ @ W + b).cpu().numpy(), (Xte_ @ W + b).cpu().numpy()
        for j in range(k):  # C choisi sur la validation uniquement
            auc = _auc(yva[:, j], sva[:, j])
            if auc > best_auc[j]:
                best_auc[j], chosen[j] = auc, C
                zva[:, j], zte[:, j] = sva[:, j], ste[:, j]
        print(f"  logreg C={C} terminé", flush=True)
    return zva, zte, {"C": chosen}


def logistic_regression_sklearn(Xtr, ytr, Xva, yva, Xte, Cs=(0.01, 0.1, 1.0), seed=0):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    zva, zte, chosen = np.zeros((len(Xva), ytr.shape[1])), np.zeros((len(Xte), ytr.shape[1])), []
    for j in range(ytr.shape[1]):
        best = None
        for C in Cs:  # C choisi sur la validation uniquement
            m = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(Xtr, ytr[:, j])
            auc = _auc(yva[:, j], m.decision_function(Xva))
            if best is None or auc > best[0]:
                best = (auc, m, C)
        zva[:, j], zte[:, j] = best[1].decision_function(Xva), best[1].decision_function(Xte)
        chosen.append(best[2])
    return zva, zte, {"C": chosen}


def xgboost(Xtr, ytr, Xva, yva, Xte, seed=0, use_gpu=True):
    import xgboost as xgb
    zva, zte, iters = np.zeros((len(Xva), ytr.shape[1])), np.zeros((len(Xte), ytr.shape[1])), []
    for j in range(ytr.shape[1]):
        both = 0 < yva[:, j].sum() < len(yva)  # arrêt anticipé seulement si la validation contient les 2 classes
        m = xgb.XGBClassifier(n_estimators=2000 if both else 300, learning_rate=0.05, max_depth=6, subsample=0.8,
                              colsample_bytree=0.5, eval_metric="auc", early_stopping_rounds=50 if both else None,
                              tree_method="hist", device="cuda" if use_gpu else "cpu", random_state=seed, n_jobs=4)
        m.fit(Xtr, ytr[:, j], eval_set=[(Xva, yva[:, j])] if both else None, verbose=False)
        zva[:, j], zte[:, j] = _logit(m.predict_proba(Xva)[:, 1]), _logit(m.predict_proba(Xte)[:, 1])
        iters.append(int(getattr(m, 'best_iteration', None) or m.n_estimators))
        print(f"  xgboost classe {j + 1}/{ytr.shape[1]} : {iters[-1]} arbres", flush=True)
    return zva, zte, {"best_iteration": iters}
