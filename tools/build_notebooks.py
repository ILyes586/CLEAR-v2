"""Génère les notebooks Kaggle de CLEAR v2 (kernels/<slug>/) à partir des cellules ci-dessous.

Usage :  python tools/build_notebooks.py
Chaque notebook fonctionne sur Kaggle (/kaggle/input, /kaggle/working) et en local pour les tests
(variables d'environnement CLEAR_INPUT, CLEAR_WORK, CLEAR_TEST=1 -> petit modèle non pré-entraîné).
"""
from __future__ import annotations

import json
from pathlib import Path

USER = "ahmedahmed07"
ROOT = Path(__file__).resolve().parents[1]
CODE_DATASET = f"{USER}/clear-v2-code"
NIH = "nih-chest-xrays/data"

SETUP = r'''
import os, sys, glob, json, time, warnings
warnings.filterwarnings("ignore")
INPUT = os.environ.get("CLEAR_INPUT", "/kaggle/input")
WORK = os.environ.get("CLEAR_WORK", "/kaggle/working")
TEST = os.environ.get("CLEAR_TEST") == "1"          # test local : petit ViT, non pré-entraîné
hits = [p for pat in ("*/clearv2/__init__.py", "*/*/clearv2/__init__.py", "*/*/*/clearv2/__init__.py")
        for p in glob.glob(os.path.join(INPUT, pat))] + glob.glob(os.environ.get("CLEAR_CODE", "") + "/clearv2/__init__.py")
if hits:
    sys.path.insert(0, os.path.dirname(os.path.dirname(hits[0])))
else:  # dataset Kaggle « à plat » : on recrée le paquet clearv2 dans /tmp
    import shutil, tempfile
    src = next(os.path.dirname(p) for pat in ("*/xai.py", "*/*/xai.py", "*/*/*/xai.py") for p in glob.glob(os.path.join(INPUT, pat))
               if os.path.exists(os.path.join(os.path.dirname(p), "anomaly.py")))
    dst = os.path.join(tempfile.gettempdir(), "clearv2_code")
    shutil.copytree(src, os.path.join(dst, "clearv2"), dirs_exist_ok=True)
    sys.path.insert(0, dst)
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from clearv2.data import DISEASES
os.makedirs(WORK, exist_ok=True)
BOX_SPACE = (96, 96) if TEST else (1024, 1024)   # les boîtes NIH sont en pixels des PNG 1024x1024 fournis
print("GPU :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "aucun (CPU)", "| x", torch.cuda.device_count())
MODEL_KW = dict(backbone="vit_small_patch14_reg4_dinov2", pretrained=False, img_size=56) if TEST else dict(img_size=224)
def find_input(name):
    """Fichier produit par un notebook précédent (monté dans /kaggle/input/<notebook>/)."""
    for pat in (name, f"*/{name}", f"*/*/{name}", f"*/*/*/{name}"):
        h = glob.glob(os.path.join(INPUT, pat)) + glob.glob(os.path.join(WORK, pat))
        if h:
            return h[0]
    raise FileNotFoundError(name)
'''


_N = [0]


def _id():
    _N[0] += 1
    return f"c{_N[0]:03d}"


def md(s):
    return {"cell_type": "markdown", "id": _id(), "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "id": _id(), "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


# =========================================================================== 01 préparation
NB01 = [
    md("""# CLEAR v2 · 01 — Données : split officiel et cache des images
**Objectif** : préparer NIH ChestX-ray14 une seule fois pour tous les notebooks suivants.
* split **officiel** NIH (`train_val_list.txt` / `test_list.txt`), validation = 10 % des **patients** de train_val ;
* vérification automatique : **aucun patient** partagé entre train, validation et test ;
* nettoyage : âges impossibles (> 100 ans) mis à manquant ;
* normaux « propres » pour la détection d'anomalies : patients dont **toutes** les images sont *No Finding* ;
* cache : toutes les images redimensionnées une fois en 256×256 (niveaux de gris) → entraînement rapide."""),
    code(SETUP),
    code(r'''
from clearv2.data import find_nih_root, index_images, load_metadata, official_split, curated_normals, build_cache, find_file
root = find_nih_root(INPUT)
print("NIH :", root)
meta = load_metadata(root)
df = official_split(meta, root, val_frac=0.1, seed=42)
paths = index_images(root)
missing = (~df["image"].isin(paths)).sum()
assert missing == 0, f"{missing} images introuvables"
df["normal_curated"] = curated_normals(df, "train") | curated_normals(df, "val")
print(f"{len(df):,} images | {df['patient'].nunique():,} patients")
'''),
    md("## Statistiques du split (à mettre dans l'article, tableau 1)"),
    code(r'''
summary = df.groupby("split").agg(images=("image", "size"), patients=("patient", "nunique"),
                                  normal=("normal", "sum"), normal_curated=("normal_curated", "sum"),
                                  age_median=("age", "median"), female=("sex", lambda s: (s == "F").mean()),
                                  view_AP=("view", lambda s: (s == "AP").mean())).reindex(["train", "val", "test"])
display(summary) if "display" in dir() else print(summary)
prev = df.groupby("split")[DISEASES].sum().T.reindex(columns=["train", "val", "test"])
print(prev)
summary.to_csv(f"{WORK}/split_summary.csv"); prev.to_csv(f"{WORK}/split_prevalence.csv")
'''),
    code(r'''
size = 64 if TEST else 256
order = df.index.to_numpy()
df["cache_row"] = np.arange(len(df))
t0 = time.time()
build_cache([paths[n] for n in df["image"]], f"{WORK}/cache_{size}.npy", size=size, workers=os.cpu_count() or 4)
df.to_csv(f"{WORK}/splits.csv", index=False)
bbox = find_file(root, "BBox_List_2017.csv")
if bbox is not None:
    b = pd.read_csv(bbox).iloc[:, :6]
    b.columns = ["image", "label", "x", "y", "w", "h"]
    b["label"] = b["label"].replace({"Infiltrate": "Infiltration"})
    b = b.merge(df[["image", "split", "cache_row", "orig_w", "orig_h"]], on="image", how="inner")
    b.to_csv(f"{WORK}/bboxes.csv", index=False)
    print("boîtes par split :", b["split"].value_counts().to_dict())
json.dump({"cache_size": size, "n_images": len(df), "minutes": (time.time() - t0) / 60}, open(f"{WORK}/prep_info.json", "w"))
print(f"cache prêt en {(time.time() - t0) / 60:.1f} min")
'''),
]

# =========================================================================== 02 supervisé
NB02 = [
    md("""# CLEAR v2 · 02 — Classification supervisée : jusqu'où faut-il fine-tuner ?
Même encodeur **DINOv2 ViT-B/14 + registres** (pré-entraîné sur images naturelles, aucune image NIH vue),
même tête **MLP GELU**, même split officiel. On compare :

| stratégie | ce qui est entraîné |
|---|---|
| `frozen` (linear probe) | la tête seulement, sur les représentations gelées |
| `partial` k=4 | les 4 derniers blocs + la tête (layer-wise LR decay) |
| `lora` | matrices de rang 8 dans l'attention (< 2 % des paramètres) |
| régression logistique / XGBoost | modèles classiques sur les **mêmes** représentations gelées |

Chaque run sauvegarde les **probabilités image par image** (val et test) → IC bootstrap, calibration, seuils, sous-groupes."""),
    code(SETUP),
    code(r'''
# ---- runs de ce notebook (modifier pour ajouter k=2, 8, full, ou d'autres seeds) ----
RUNS = [dict(mode="frozen"), dict(mode="partial", k=4), dict(mode="lora", lora_rank=8)]
SEED = 0
'''),
    code(r'''
from clearv2.train import run_training
df = pd.read_csv(find_input("splits.csv"))
cache = find_input("cache_256.npy") if not TEST else find_input("cache_64.npy")
extra = dict(epochs=2, max_train=None, num_workers=0, batch_size=16, head_epochs=5) if TEST else {}
results = []
for r in RUNS:
    r = dict(r); seed = r.pop("seed", SEED); tag = r.pop("tag", None)
    name = (tag or f"{r['mode']}" + (f"_k{r['k']}" if r["mode"] == "partial" else "")) + f"_s{seed}"
    print("\n=====", name)
    info = run_training({**r, **MODEL_KW, **extra, "seed": seed}, df, cache, f"{WORK}/runs/{name}")
    results.append({"run": name, **{k: info[k] for k in ("trainable_params", "minutes", "val_macro_auroc", "test_macro_auroc")}})
pd.DataFrame(results).to_csv(f"{WORK}/supervised_summary.csv", index=False)
pd.DataFrame(results)
'''),
]

# 02c : profondeur de fine-tuning (k=8 et complet), même protocole que 02
NB02C = [dict(c) for c in NB02]
NB02C[0] = md("""# CLEAR v2 · 02c — Profondeur du fine-tuning : k = 8 blocs et fine-tuning complet
Suite du notebook 02 (même split, même tête, même recette). Avec 02 on obtient la courbe
« performance vs paramètres entraînés » : tête seule → LoRA → 4 blocs → 8 blocs → 12 blocs.""")
NB02C[2] = code(r'''
RUNS = [dict(mode="partial", k=8), dict(mode="full")]
SEED = 0
''')

# =========================================================================== 02b baselines
NB02B = [
    md("""# CLEAR v2 · 02b — Baselines classiques sur les représentations gelées de DINOv2
Régression logistique et XGBoost entraînés sur **exactement les mêmes vecteurs** (CLS + moyenne des patchs)
que le linear probe du notebook 02, même split officiel. Hyperparamètres choisis sur la validation uniquement."""),
    code(SETUP),
    code(r'''
import faulthandler; faulthandler.enable()          # en cas de crash natif, la pile s'affiche dans le log
SEED = 0
df = pd.read_csv(find_input("splits.csv"))
results = []
WORK_RUNS = WORK
'''),
    md("## Baselines classiques sur les représentations gelées (même split)"),
    code(r'''
from clearv2.baselines import logistic_regression, xgboost
from clearv2.metrics import save_probs, per_class
F = np.load(find_input(f"runs/frozen_s{SEED}/features.npz") if not TEST else f"{WORK}/runs/frozen_s{SEED}/features.npz")
Y = lambda s: df.loc[df.split == s, DISEASES].to_numpy()
for name, fn in (("logreg", logistic_regression), ("xgboost", xgboost)):
    t0 = time.time()
    kw = {"use_gpu": torch.cuda.is_available()} if name == "xgboost" else {}
    zva, zte, extra_info = fn(F["train"], Y("train"), F["val"], Y("val"), F["test"], seed=SEED, **kw)
    out = f"{WORK}/runs/{name}_s{SEED}"; os.makedirs(out, exist_ok=True)
    for s, z in (("val", zva), ("test", zte)):
        save_probs(f"{out}/probs_{s}.csv", df[df.split == s], Y(s), z, DISEASES)
    auc = per_class(Y("test"), zte, DISEASES)["auroc"].mean()
    json.dump({"mode": name, "minutes": (time.time() - t0) / 60, "test_macro_auroc": auc, **extra_info},
              open(f"{out}/run_info.json", "w"), default=str)
    results.append({"run": name, "trainable_params": None, "minutes": (time.time() - t0) / 60, "test_macro_auroc": auc})
    print(name, f"test macro-AUROC {auc:.4f}")
pd.DataFrame(results).to_csv(f"{WORK}/baselines_summary.csv", index=False)
pd.DataFrame(results)
'''),
]

# =========================================================================== 03 anomalies
NB03 = [
    md("""# CLEAR v2 · 03 — Détection d'anomalies apprise uniquement sur des radiographies normales
Idée : le modèle ne voit **que des patients sains** (normaux « propres » du train). Une radiographie malade
s'écarte de la distribution normale → score d'anomalie élevé + **carte d'anomalie** (l'explication EST la décision).

* représentations : patchs gelés de **DINOv2** (aucun entraînement du réseau, aucun label de maladie) ;
* **PaDiM** : une gaussienne par position de patch et par incidence (PA/AP) ;
* **kNN / PatchCore** : distance au patch normal le plus proche ;
* évaluation : normal vs anormal (test), détection par maladie à **95 % de spécificité** (seuil fixé sur les normaux de validation)."""),
    code(SETUP),
    code(r'''
from clearv2.model import CXRModel
from clearv2.anomaly import random_projection, patch_features, fit_by_view, score_by_view, build_bank, score_knn, image_score
df = pd.read_csv(find_input("splits.csv"))
cache = find_input("cache_64.npy" if TEST else "cache_256.npy")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
kw = {k: v for k, v in MODEL_KW.items()}
model = CXRModel(len(DISEASES), kw.pop("img_size"), **kw).to(device).eval()
img_size = MODEL_KW["img_size"]
N_NORMAL = 20000                                          # normaux propres utilisés pour apprendre « le normal »
normals = df[(df.split == "train") & (df.normal_curated == 1)]
normals = normals.sample(n=min(N_NORMAL, len(normals)), random_state=0)
val_normals = df[(df.split == "val") & (df.normal_curated == 1)]
if len(val_normals) < 20:                                  # (petit jeu de test) : on réserve 20 % des normaux
    val_normals = normals.sample(frac=0.2, random_state=1); normals = normals.drop(val_normals.index)
print(f"normaux d'apprentissage : {len(normals):,} | normaux de validation (seuil) : {len(val_normals):,}")
test = df[df.split == "test"]
workers = 0 if TEST else 4
depth = len(model.backbone.blocks)
# deux familles de représentations : dernière couche (sémantique) vs couches intermédiaires + voisinage 3x3 (type PatchCore)
FEATURES = {"last": dict(layers=None, neighborhood=False),
            "mid": dict(layers=[depth // 2 - 1, (3 * depth) // 4 - 1], neighborhood=True)}
'''),
    code(r'''
from sklearn.metrics import roc_auc_score, average_precision_score
y_abn = 1 - test["normal"].to_numpy()
scores, rows, det = {}, [], []
for fname, fkw in FEATURES.items():
    t0 = time.time()
    c = model.backbone.num_features * (len(fkw["layers"]) if fkw["layers"] else 1)
    proj = random_projection(c, d=128, seed=0)
    pf = lambda d: patch_features(model, cache, d.cache_row.to_numpy(), img_size, proj, device, workers=workers, **fkw)
    F_norm, F_valn, F_test = pf(normals), pf(val_normals), pf(test)
    stats = fit_by_view(F_norm, normals.view.to_numpy())
    bank = build_bank(F_norm, n_bank=100_000 if not TEST else 2000)
    for sname, fn in (("padim", lambda F, v: score_by_view(F, v, stats)), ("knn", lambda F, v: score_knn(F, bank, device))):
        name = f"{sname}_{fname}"
        s_val, s_test = fn(F_valn, val_normals.view.to_numpy()), fn(F_test, test.view.to_numpy())
        scores[name] = s_test.astype(np.float16)
        np.save(f"{WORK}/patch_scores_{name}_test.npy", scores[name])
        iv, it = image_score(s_val), image_score(s_test)
        thr = np.quantile(iv, 0.95)                           # 95 % de spécificité sur les normaux de validation
        rows.append({"method": name, "auroc_normal_vs_abnormal": roc_auc_score(y_abn, it),
                     "auprc": average_precision_score(y_abn, it), "specificity_test_normals": float((it[y_abn == 0] < thr).mean())})
        for d in DISEASES:
            m = test[d].to_numpy() == 1
            det.append({"method": name, "disease": d, "n": int(m.sum()), "detection_rate@95spec": float((it[m] >= thr).mean()),
                        "auroc_vs_normals": roc_auc_score(np.r_[np.ones(m.sum()), np.zeros((y_abn == 0).sum())],
                                                          np.r_[it[m], it[y_abn == 0]]) if m.sum() else np.nan})
        pd.DataFrame({"image": test.image, "patient": test.patient, "score": it, "abnormal": y_abn}).to_csv(
            f"{WORK}/anomaly_scores_{name}_test.csv", index=False)
    del F_norm, F_valn, F_test
    print(fname, f"{(time.time() - t0) / 60:.1f} min")
res = pd.DataFrame(rows); detection = pd.DataFrame(det)
res.to_csv(f"{WORK}/anomaly_summary.csv", index=False); detection.to_csv(f"{WORK}/anomaly_per_disease.csv", index=False)
print(res); detection.pivot(index="disease", columns="method", values="auroc_vs_normals").round(3)
'''),
    md("## Localisation : la carte d'anomalie tombe-t-elle dans la boîte du radiologue ?"),
    code(r'''
from clearv2.xai import box_metrics
try:
    boxes = pd.read_csv(find_input("bboxes.csv")); boxes = boxes[boxes.split == "test"]
except FileNotFoundError:
    boxes = pd.DataFrame()
pos = {n: i for i, n in enumerate(test.image)}
gh, gw = model.grid
loc = []
for name, s_test in scores.items():
    for _, b in boxes.iterrows():
        if b.image not in pos:
            continue
        m = box_metrics(s_test[pos[b.image]].reshape(gh, gw).astype(np.float32), (b.x, b.y, b.w, b.h), img_size, BOX_SPACE)
        loc.append({"method": name, "disease": b.label, **m})
loc = pd.DataFrame(loc)
if len(loc):
    loc.to_csv(f"{WORK}/anomaly_localization.csv", index=False)
    print(loc.groupby("method")[["hit", "energy_in_box", "box_area_frac"]].mean())
'''),
]

# =========================================================================== 04 évaluation + XAI
NB04 = [
    md("""# CLEAR v2 · 04 — Évaluation rigoureuse et explicabilité évaluée
* IC 95 % par **bootstrap des patients**, comparaisons **appariées** avec correction de **Holm** ;
* **calibration** (température par maladie, ECE, Brier) ;
* **seuils** choisis sur la validation (Youden, F1, sensibilité 90 %) → alertes pour 1000 images ;
* **sous-groupes** : sexe, âge, incidence ;
* **XAI** : Grad-CAM, Chefer, Rollout, Integrated Gradients vs carte aléatoire — fidélité (suppression/insertion) et localisation (boîtes)."""),
    code(SETUP),
    code(r'''
from clearv2.metrics import load_probs, bootstrap_ci, paired_bootstrap, fit_temperature, apply_temperature, calibration_table, \
    choose_thresholds, operating_table, subgroup_table
B = 200 if TEST else 1000
runs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(INPUT, "**", "probs_test.csv"), recursive=True)} |
              {os.path.dirname(p) for p in glob.glob(os.path.join(WORK, "**", "probs_test.csv"), recursive=True)})
print([os.path.basename(r) for r in runs])
table, P = [], {}
for r in runs:
    name = os.path.basename(r)
    meta, y, z, p = load_probs(f"{r}/probs_test.csv", DISEASES)
    _, yv, zv, pv = load_probs(f"{r}/probs_val.csv", DISEASES)
    P[name] = dict(meta=meta, y=y, z=z, p=p, yv=yv, zv=zv, pv=pv)
    ci = bootstrap_ci(y, p, meta.patient.to_numpy(), DISEASES, n_boot=B)
    ci.insert(0, "run", name); table.append(ci)
ci_all = pd.concat(table); ci_all.to_csv(f"{WORK}/ci_per_run.csv", index=False)
ci_all[ci_all.disease == "MACRO"][["run", "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi"]]
'''),
    code(r'''
ref = max(P, key=lambda k: ci_all[(ci_all.run == k) & (ci_all.disease == "MACRO")].auroc.iloc[0])
print("modèle de référence :", ref)
comp = []
for k in P:
    if k == ref:
        continue
    pb = paired_bootstrap(P[ref]["y"], P[ref]["p"], P[k]["p"], P[ref]["meta"].patient.to_numpy(), DISEASES, n_boot=B)
    pb.insert(0, "vs", k); comp.append(pb)
comp = pd.concat(comp) if comp else pd.DataFrame(); comp.to_csv(f"{WORK}/paired_comparisons.csv", index=False)
comp[comp.disease == "MACRO"] if len(comp) else comp
'''),
    code(r'''
R = P[ref]
T = fit_temperature(R["zv"], R["yv"])
cal = calibration_table(R["y"], R["p"], apply_temperature(R["z"], T), DISEASES); cal.to_csv(f"{WORK}/calibration.csv", index=False)
thr = choose_thresholds(R["yv"], apply_temperature(R["zv"], T), DISEASES)
ops = pd.concat([operating_table(R["y"], apply_temperature(R["z"], T), thr, DISEASES, rule) for rule in ("youden", "f1", "sens90")])
ops.to_csv(f"{WORK}/operating_points.csv", index=False)
sub = subgroup_table(R["meta"], R["y"], R["p"], DISEASES); sub.to_csv(f"{WORK}/subgroups.csv", index=False)
print(cal[["ece_raw", "ece_cal"]].mean()); print(ops.groupby("rule")[["sensitivity", "ppv", "alerts_per_1000"]].mean()); sub
'''),
    code(r'''
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k in P:
    info = json.load(open(glob.glob(os.path.join(INPUT, "**", k, "run_info.json"), recursive=True)[0] if glob.glob(os.path.join(INPUT, "**", k, "run_info.json"), recursive=True) else os.path.join(WORK, "runs", k, "run_info.json")))
    m = ci_all[(ci_all.run == k) & (ci_all.disease == "MACRO")].iloc[0]
    tp = info.get("trainable_params") or 1
    ax[0].errorbar(tp, m.auroc, yerr=[[m.auroc - m.auroc_lo], [m.auroc_hi - m.auroc]], fmt="o", capsize=3)
    ax[0].annotate(k, (tp, m.auroc), fontsize=8)
ax[0].set_xscale("log"); ax[0].set_xlabel("paramètres entraînés"); ax[0].set_ylabel("macro-AUROC test (IC 95 %)")
sub_ops = ops[ops.rule == "sens90"]
ax[1].barh(sub_ops.disease, sub_ops.alerts_per_1000, label="alertes / 1000"); ax[1].barh(sub_ops.disease, sub_ops.cases_per_1000, label="cas réels / 1000")
ax[1].legend(); ax[1].set_title(f"{ref} · sensibilité 90 %"); plt.tight_layout(); plt.savefig(f"{WORK}/fig_pareto_alerts.png", dpi=150)
'''),
    md("## Explicabilité : quelle méthode est fidèle et localise bien ?"),
    code(r'''
from clearv2.model import CXRModel, setup_finetuning
from clearv2.data import CXRDataset
from clearv2.xai import AttentionRecorder, explain, deletion_insertion, auc_curve, box_metrics
from scipy.stats import wilcoxon
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
xai_run = next((k for k in P if k.startswith("partial")), next((k for k in P if k.startswith("lora")), None))
ckpt = glob.glob(os.path.join(INPUT, "**", xai_run, "best.pt"), recursive=True) + glob.glob(os.path.join(WORK, "runs", xai_run, "best.pt"))
info = json.load(open(os.path.join(os.path.dirname(ckpt[0]), "run_info.json")))
kw = dict(MODEL_KW); img_size = kw.pop("img_size")
model = CXRModel(len(DISEASES), img_size, **{**kw, "pretrained": False})
setup_finetuning(model, info["mode"], info.get("k") or 4, info.get("lora_rank") or 8)
model.load_state_dict(torch.load(ckpt[0], map_location="cpu")); model.to(device).eval()
rec = AttentionRecorder(model)
df = pd.read_csv(find_input("splits.csv")); cache = find_input("cache_64.npy" if TEST else "cache_256.npy")
test = df[df.split == "test"].reset_index(drop=True)
CLASSES = ["Cardiomegaly", "Effusion", "Nodule"] ; N_PER_CLASS = 3 if TEST else 100
METHODS = ["gradcam", "chefer", "rollout", "ig", "random"]
fr = np.array([0, .05, .1, .2, .3, .4, .5])
boxes = pd.read_csv(find_input("bboxes.csv")) if glob.glob(os.path.join(INPUT, "**", "bboxes.csv"), recursive=True) else pd.DataFrame(columns=["image"])
rows = []
for c in CLASSES:
    j = DISEASES.index(c)
    pidx = np.where((R["y"][:, j] == 1))[0]
    pidx = pidx[np.argsort(-R["p"][pidx, j])][: N_PER_CLASS * 3]              # positifs les mieux reconnus
    pidx = np.random.default_rng(0).choice(pidx, size=min(N_PER_CLASS, len(pidx)), replace=False)
    ds = CXRDataset(cache, test.loc[pidx, "cache_row"].to_numpy(), None, img_size, False)
    for n, i in enumerate(pidx):
        x = ds[n][None].to(device)
        for meth in METHODS:
            m = explain(model, rec, x, j, meth, ig_steps=8 if TEST else 24)
            d, ins = deletion_insertion(model, x, j, m, fr)
            row = {"class": c, "image": test.image[i], "method": meth, "p0": float(d[0]),
                   "deletion_auc": auc_curve(fr, d / max(d[0], 1e-6)), "insertion_auc": auc_curve(fr, ins / max(d[0], 1e-6))}
            bb = boxes[(boxes.image == test.image[i]) & (boxes.get("label", "") == c)] if len(boxes) else []
            if len(bb):
                b = bb.iloc[0]
                row.update(box_metrics(m, (b.x, b.y, b.w, b.h), img_size, BOX_SPACE))
            rows.append(row)
xai = pd.DataFrame(rows); xai.to_csv(f"{WORK}/xai_faithfulness.csv", index=False)
summary = xai.groupby(["class", "method"])[["deletion_auc", "insertion_auc"]].median().unstack("class")
summary
'''),
    code(r'''
# chaque méthode vs carte aléatoire, sur les mêmes images : Wilcoxon apparié (suppression : plus bas = plus fidèle)
tests = []
for c in CLASSES:
    base = xai[(xai["class"] == c) & (xai.method == "random")].set_index("image")
    for meth in METHODS[:-1]:
        cur = xai[(xai["class"] == c) & (xai.method == meth)].set_index("image")
        dlt = (cur.deletion_auc - base.deletion_auc.reindex(cur.index)).dropna()
        p = wilcoxon(dlt).pvalue if len(dlt) > 5 and np.any(dlt != 0) else np.nan
        tests.append({"class": c, "method": meth, "n": len(dlt), "median_delta_deletion_vs_random": float(dlt.median()),
                      "win_rate": float((dlt < 0).mean()), "wilcoxon_p": p})
tests = pd.DataFrame(tests); tests.to_csv(f"{WORK}/xai_tests.csv", index=False); tests
'''),
    code(r'''
# figure qualitative : une image par classe, toutes les méthodes
import torch.nn.functional as Fnn
fig, axes = plt.subplots(len(CLASSES), len(METHODS) + 1, figsize=(2.3 * (len(METHODS) + 1), 2.4 * len(CLASSES)))
for r_, c in enumerate(CLASSES):
    img_name = xai[xai["class"] == c].image.iloc[0]
    i = int(test.index[test.image == img_name][0]); j = DISEASES.index(c)
    x = CXRDataset(cache, [test.cache_row[i]], None, img_size, False)[0][None].to(device)
    axes[r_, 0].imshow(x[0, 0].cpu(), cmap="gray"); axes[r_, 0].set_title(c, fontsize=9)
    for k_, meth in enumerate(METHODS):
        m = explain(model, rec, x, j, meth, ig_steps=8 if TEST else 24)
        up = Fnn.interpolate(torch.tensor(m)[None, None], size=(img_size, img_size), mode="bilinear")[0, 0]
        axes[r_, k_ + 1].imshow(x[0, 0].cpu(), cmap="gray"); axes[r_, k_ + 1].imshow(up, cmap="jet", alpha=0.4)
        axes[r_, k_ + 1].set_title(meth, fontsize=9)
for a in axes.ravel():
    a.axis("off")
plt.tight_layout(); plt.savefig(f"{WORK}/fig_xai_examples.png", dpi=150)
print("Fichiers :", sorted(os.listdir(WORK)))
'''),
]

# =========================================================================== 02s : seeds supplémentaires
def make_seed_nb(seed):
    nb = [dict(c) for c in NB02]
    nb[0] = md(f"""# CLEAR v2 · 02s{seed} — Robustesse : seed {seed}
Mêmes configurations que 02/02c (tête seule, 4 blocs, 8 blocs, complet), seed = {seed}.
Avec les seeds 0, 1, 2 on rapporte **moyenne ± écart-type** et un **ensemble** des 3 seeds.""")
    nb[2] = code(f"""
RUNS = [dict(mode="frozen"), dict(mode="partial", k=4), dict(mode="partial", k=8), dict(mode="full")]
SEED = {seed}
""")
    return nb


NB02S1, NB02S2 = make_seed_nb(1), make_seed_nb(2)


# =========================================================================== 02L : LoRA avec une recette PEFT correcte
def make_lora_nb(title, runs_code):
    nb = [dict(c) for c in NB02]
    nb[0] = md(f"""# CLEAR v2 · {title}
Dans 02, LoRA utilisait le lr du backbone (5e-5 avec layer-wise decay) : trop faible pour des adaptateurs initialisés à zéro
(la validation montait encore à la dernière epoch). Ici : **lr LoRA constant sans LLRD** (recette PEFT usuelle),
tête et reste du protocole identiques (split officiel, 15 epochs, early stopping, même augmentation).""")
    nb[2] = code(runs_code)
    return nb


NB02L1 = make_lora_nb("02L1 — LoRA r=8, lr 5e-4, seeds 0-1-2", """
RUNS = [dict(mode="lora", lora_rank=8, lr_lora=5e-4, tag="lora5e4", seed=s) for s in (0, 1, 2)]
SEED = 0
""")
NB02L2 = make_lora_nb("02L2 — LoRA r=8, sensibilité au lr (1e-3, seed 0)", """
RUNS = [dict(mode="lora", lora_rank=8, lr_lora=1e-3, tag="lora1e3", seed=0)]
SEED = 0
""")

# =========================================================================== 05 : XAI sur toutes les boîtes
NB05 = [
    md("""# CLEAR v2 · 05 — Explicabilité évaluée sur les 984 boîtes des radiologues
Pour **chaque** boîte annotée du test (8 maladies), on calcule la carte de chaque méthode pour la maladie de la boîte :
* **localisation** : hit (le maximum tombe dans la boîte), énergie dans la boîte, comparée à la surface de la boîte ;
* **fidélité** : courbes de suppression / insertion ;
* deux modèles : fine-tuning **complet** et **4 blocs** → la profondeur du fine-tuning change-t-elle la qualité des explications ?
* tests appariés (Wilcoxon / McNemar) contre la carte aléatoire et entre méthodes, IC bootstrap par image."""),
    code(SETUP),
    code(r"""
from clearv2.model import CXRModel, setup_finetuning
from clearv2.data import CXRDataset
from clearv2.xai import AttentionRecorder, explain, deletion_insertion, auc_curve, box_metrics
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = pd.read_csv(find_input("splits.csv")); cache = find_input("cache_64.npy" if TEST else "cache_256.npy")
test = df[df.split == "test"].reset_index(drop=True)
pos = {n: i for i, n in enumerate(test.image)}
boxes = pd.read_csv(find_input("bboxes.csv")); boxes = boxes[(boxes.split == "test") & boxes.image.isin(pos)].reset_index(drop=True)
if TEST:
    boxes = boxes.head(12)
print("boîtes :", len(boxes)); print(boxes.label.value_counts())
METHODS = ["gradcam", "chefer", "rollout", "ig", "random"]
fr = np.array([0, .05, .1, .2, .3, .4, .5])
kw = dict(MODEL_KW); img_size = kw.pop("img_size")

def load_model(run):
    ck = glob.glob(os.path.join(INPUT, "**", run, "best.pt"), recursive=True) + glob.glob(os.path.join(WORK, "runs", run, "best.pt"))
    info = json.load(open(os.path.join(os.path.dirname(ck[0]), "run_info.json")))
    m = CXRModel(len(DISEASES), img_size, **{**kw, "pretrained": False})
    setup_finetuning(m, info["mode"], info.get("k") or 4, info.get("lora_rank") or 8)
    m.load_state_dict(torch.load(ck[0], map_location="cpu")); return m.to(device).eval()
"""),
    code(r"""
XAI_RUNS = ["full_s0", "partial_k4_s0"]
rows = []
for run in XAI_RUNS:
    model = load_model(run); rec = AttentionRecorder(model); t0 = time.time()
    ds = CXRDataset(cache, test.cache_row.to_numpy()[[pos[n] for n in boxes.image]], None, img_size, False)
    for n, b in boxes.iterrows():
        x = ds[n][None].to(device); j = DISEASES.index(b.label)
        torch.manual_seed(n)                                   # carte aléatoire reproductible
        for meth in METHODS:
            m = explain(model, rec, x, j, meth, ig_steps=8 if TEST else 24)
            d, ins = deletion_insertion(model, x, j, m, fr)
            rows.append({"run": run, "label": b.label, "image": b.image, "method": meth, "p0": float(d[0]),
                         "deletion_auc": auc_curve(fr, d / max(d[0], 1e-6)), "insertion_auc": auc_curve(fr, ins / max(d[0], 1e-6)),
                         **box_metrics(m, (b.x, b.y, b.w, b.h), img_size, BOX_SPACE)})
        if n % 100 == 0:
            print(run, n, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    rec.remove() if hasattr(rec, "remove") else None
    del model; torch.cuda.empty_cache()
xb = pd.DataFrame(rows); xb["hit"] = xb.hit.astype(float)
xb.to_csv(f"{WORK}/xai_boxes_all.csv", index=False)
xb.groupby(["run", "method"])[["hit", "energy_in_box", "box_area_frac", "deletion_auc", "insertion_auc"]].mean().round(3)
"""),
    code(r"""
# IC bootstrap (par image) + tests appariés contre la carte aléatoire
from scipy.stats import wilcoxon
from scipy.stats import binomtest                         # McNemar exact = test binomial sur les paires discordantes
rng = np.random.default_rng(0); B = 200 if TEST else 2000
summ, tests = [], []
for (run, meth), g in xb.groupby(["run", "method"]):
    g = g.reset_index(drop=True); idx = rng.integers(0, len(g), (B, len(g)))
    r = {"run": run, "method": meth, "n": len(g)}
    for col in ("hit", "energy_in_box", "deletion_auc", "insertion_auc"):
        v = g[col].to_numpy(); bs = v[idx].mean(1)
        r.update({col: v.mean(), f"{col}_lo": np.quantile(bs, .025), f"{col}_hi": np.quantile(bs, .975)})
    summ.append(r)
    if meth != "random":
        base = xb[(xb.run == run) & (xb.method == "random")].reset_index(drop=True)
        a, c_ = g.hit.astype(bool).to_numpy(), base.hit.astype(bool).to_numpy()
        b10, b01 = int(np.sum(a & ~c_)), int(np.sum(~a & c_))
        tests.append({"run": run, "method": meth,
                      "p_mcnemar_hit": binomtest(min(b10, b01), b10 + b01, 0.5).pvalue if (b10 + b01) else np.nan,
                      "p_wilcoxon_energy": wilcoxon(g.energy_in_box - base.energy_in_box).pvalue,
                      "p_wilcoxon_deletion": wilcoxon(g.deletion_auc - base.deletion_auc).pvalue})
summ = pd.DataFrame(summ); tests = pd.DataFrame(tests)
summ.to_csv(f"{WORK}/xai_boxes_summary.csv", index=False); tests.to_csv(f"{WORK}/xai_boxes_tests.csv", index=False)
per_class = xb.pivot_table(index="label", columns=["run", "method"], values="hit").round(2)
per_class.to_csv(f"{WORK}/xai_boxes_hit_per_class.csv")
print(tests.round(4)); summ.round(3)
"""),
    code(r"""
# figure : une boîte par maladie, carte Chefer et Grad-CAM du modèle complet, boîte du radiologue en vert
import torch.nn.functional as Fnn, matplotlib.patches as mp
model = load_model(XAI_RUNS[0]); rec = AttentionRecorder(model)
ex = boxes.groupby("label").head(1).reset_index(drop=True)
fig, axes = plt.subplots(3, len(ex), figsize=(2.4 * len(ex), 7.4))
for c_, b in ex.iterrows():
    i = pos[b.image]; j = DISEASES.index(b.label)
    x = CXRDataset(cache, [test.cache_row[i]], None, img_size, False)[0][None].to(device)
    s = img_size / BOX_SPACE[0]
    for r_, meth in enumerate([None, "chefer", "gradcam"]):
        a = axes[r_, c_]; a.imshow(x[0, 0].cpu(), cmap="gray")
        if meth:
            m = explain(model, rec, x, j, meth)
            a.imshow(Fnn.interpolate(torch.tensor(m)[None, None], size=(img_size, img_size), mode="bilinear")[0, 0], cmap="jet", alpha=.4)
        a.add_patch(mp.Rectangle((b.x * s, b.y * s), b.w * s, b.h * s, fill=False, ec="lime", lw=1.5))
        a.set_title(b.label if meth is None else meth, fontsize=8); a.axis("off")
plt.tight_layout(); plt.savefig(f"{WORK}/fig_xai_boxes.png", dpi=150)
print("Fichiers :", sorted(os.listdir(WORK)))
"""),
]

# =========================================================================== 05b : cartes des meilleurs exemples (figure de l'article)
NB05B = [
    md("""# CLEAR v2 · 05b — Cartes XAI des meilleurs exemples par maladie
Candidats choisis à partir de `xai_boxes_all.csv` (modèle complet seed 0) : le maximum Chefer tombe dans la boîte,
classés par énergie dans la boîte (Chefer + Grad-CAM). On sauvegarde image, cartes et boîte pour dessiner la figure en local."""),
    code(SETUP),
    code(r"""
from clearv2.model import CXRModel, setup_finetuning
from clearv2.data import CXRDataset
from clearv2.xai import AttentionRecorder, explain
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = pd.read_csv(find_input("splits.csv")); cache = find_input("cache_256.npy")
test = df[df.split == "test"].reset_index(drop=True); pos = {n: i for i, n in enumerate(test.image)}
boxes = pd.read_csv(find_input("bboxes.csv")); boxes = boxes[(boxes.split == "test") & boxes.image.isin(pos)]
kw = dict(MODEL_KW); img_size = kw.pop("img_size")
ck = glob.glob(os.path.join(INPUT, "**", "full_s0", "best.pt"), recursive=True)
info = json.load(open(os.path.join(os.path.dirname(ck[0]), "run_info.json")))
model = CXRModel(len(DISEASES), img_size, **{**kw, "pretrained": False})
setup_finetuning(model, info["mode"], info.get("k") or 4, info.get("lora_rank") or 8)
model.load_state_dict(torch.load(ck[0], map_location="cpu")); model = model.to(device).eval()
rec = AttentionRecorder(model)
CAND = [('Atelectasis', '00029464_015.png'), ('Atelectasis', '00019271_064.png'), ('Atelectasis', '00020857_008.png'), ('Atelectasis', '00013187_002.png'), ('Cardiomegaly', '00001369_000.png'), ('Cardiomegaly', '00018693_004.png'), ('Cardiomegaly', '00015400_001.png'), ('Cardiomegaly', '00028607_000.png'), ('Effusion', '00015078_013.png'), ('Effusion', '00025664_002.png'), ('Effusion', '00026753_008.png'), ('Effusion', '00018253_054.png'), ('Infiltration', '00014251_029.png'), ('Infiltration', '00011366_002.png'), ('Infiltration', '00023026_008.png'), ('Infiltration', '00028518_012.png'), ('Mass', '00013911_021.png'), ('Mass', '00021179_011.png'), ('Mass', '00018101_012.png'), ('Mass', '00010277_000.png'), ('Nodule', '00026319_000.png'), ('Nodule', '00021374_000.png'), ('Nodule', '00004911_018.png'), ('Nodule', '00030413_003.png'), ('Nodule', '00003948_001.png'), ('Pneumonia', '00008291_011.png'), ('Pneumonia', '00008291_009.png'), ('Pneumonia', '00014125_042.png'), ('Pneumonia', '00013461_011.png'), ('Pneumonia', '00013625_069.png'), ('Pneumothorax', '00016429_015.png'), ('Pneumothorax', '00007471_003.png'), ('Pneumothorax', '00026886_002.png'), ('Pneumothorax', '00018055_005.png')]
out = {}
for k, (lab, img) in enumerate(CAND):
    b = boxes[(boxes.image == img) & (boxes.label == lab)].iloc[0]; j = DISEASES.index(lab)
    x = CXRDataset(cache, [test.cache_row[pos[img]]], None, img_size, False)[0][None].to(device)
    with torch.no_grad():
        p = torch.sigmoid(model(x))[0, j].item()
    maps = {m: np.asarray(explain(model, rec, x, j, m)) for m in ("chefer", "gradcam")}
    s = img_size / BOX_SPACE[0]
    out[f"{k}"] = dict(label=lab, image=img, prob=p, x=x[0, 0].cpu().numpy(), box=np.array([b.x * s, b.y * s, b.w * s, b.h * s]), **maps)
    print(k, lab, img, f"p={p:.2f}", flush=True)
import pickle; pickle.dump(out, open(f"{WORK}/xai_best_maps.pkl", "wb"))
print("Fichiers :", sorted(os.listdir(WORK)))
"""),
]

# =========================================================================== 07 : test externe + sanity check XAI
NB07 = [
    md("""# CLEAR v2 · 07 — Test externe (CheXpert, VinDr-CXR) et sanity check des cartes XAI
* **Test externe, inférence seule** : CheXpert test (500 études, consensus de 5 radiologues) + valid (200 études, 3 radiologues),
  VinDr-CXR train (15 000 images, 3 radiologues par image). Images frontales uniquement, même prétraitement que NIH
  (niveaux de gris → 256 bicubique → 224 centre), aucun réglage sur les données externes. On sauvegarde les probabilités
  des 14 sorties ; la correspondance des labels est faite à l'analyse.
* **Sanity check (Adebayo 2018)** : randomisation en cascade des poids (tête, puis blocs 12→1, puis patch embedding) du modèle
  complet ; on mesure la corrélation de Spearman avec la carte d'origine et le hit rate dans les boîtes."""),
    code(SETUP),
    code(r"""
import subprocess, torch.nn as nn
from PIL import Image
from clearv2.model import CXRModel, setup_finetuning
from clearv2.data import CXRDataset
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
kw = dict(MODEL_KW); img_size = kw.pop("img_size")

def load_model(run):
    ck = sorted(glob.glob(os.path.join(INPUT, "**", run, "best.pt"), recursive=True))
    if not ck:
        return None
    info = json.load(open(os.path.join(os.path.dirname(ck[0]), "run_info.json")))
    m = CXRModel(len(DISEASES), img_size, **{**kw, "pretrained": False})
    setup_finetuning(m, info["mode"], info.get("k") or 4, info.get("lora_rank") or 8)
    m.load_state_dict(torch.load(ck[0], map_location="cpu")); return m.to(device).eval()

def make_cache(paths, out, size=256):
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(paths), size, size))
    for i, pth in enumerate(paths):
        with Image.open(pth) as im:
            mm[i] = np.asarray(im.convert("L").resize((size, size), Image.BICUBIC), dtype=np.uint8)
        if (i + 1) % 3000 == 0:
            print("  cache", i + 1, "/", len(paths), flush=True)
    mm.flush(); return out

@torch.no_grad()
def predict(model, cache, n, bs=128):
    ds = CXRDataset(cache, np.arange(n), None, img_size, False)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=0 if TEST else 4)
    out = []
    for x in dl:
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()
"""),
    code(r"""
# ---- CheXpert (miroir CheXlocalize) : test + valid, frontales
ext = {}
try:
    lab_files = glob.glob(os.path.join(INPUT, "**", "CheXpert", "*_labels.csv"), recursive=True)
    print(lab_files)
    jpgs = glob.glob(os.path.join(INPUT, "**", "CheXpert", "**", "*.jpg"), recursive=True)
    norm = lambda q: "/".join(q.replace("\\", "/").split("/")[-3:])          # patientX/studyY/viewZ.jpg
    idx = {}
    for q in jpgs:
        part = "test" if "/test/" in q.replace("\\", "/") else "valid"
        idx[(part, norm(q))] = q
    rows = []
    for lf in lab_files:
        part = "test" if "test" in os.path.basename(lf) else "valid"
        L = pd.read_csv(lf); print(os.path.basename(lf), L.columns.tolist()[:6])
        pc = [c for c in L.columns if L[c].astype(str).str.contains("patient").any()][0]
        if L[pc].astype(str).str.endswith(".jpg").any():
            L = L[L[pc].str.contains("frontal")].copy()
            L["file"] = [idx.get((part, norm(v))) for v in L[pc]]
        else:                                             # labels par étude : toutes les vues frontales de l'étude
            st = {}
            for (pt, k), q in idx.items():
                if pt == part and "frontal" in k:
                    st.setdefault("/".join(k.split("/")[:2]), []).append(q)
            L = L.assign(file=[st.get("/".join(str(v).replace("\\", "/").rstrip("/").split("/")[-2:]), [None]) for v in L[pc]]).explode("file")
        L["part"] = part
        print(part, len(L), "frontales,", L.file.notna().sum(), "trouvées")
        rows.append(L[L.file.notna()])
    cx = pd.concat(rows, ignore_index=True)
    make_cache(cx.file.tolist(), f"{WORK}/cache_chexpert.npy"); cx.to_csv(f"{WORK}/ext_chexpert_meta.csv", index=False)
    ext["chexpert"] = (f"{WORK}/cache_chexpert.npy", len(cx))
except Exception as e:
    print("CheXpert ÉCHEC :", repr(e))

# ---- VinDr-CXR (train, 15 000 images labellisées par 3 radiologues)
try:
    tr = [p for p in glob.glob(os.path.join(INPUT, "**", "train.csv"), recursive=True) if "vinbig" in p.lower()][0]
    V = pd.read_csv(tr); print(tr, V.shape, V.columns.tolist())
    ids = sorted(V.image_id.unique())
    pngs = {os.path.basename(q)[:-4]: q for q in glob.glob(os.path.join(os.path.dirname(tr), "train", "*.png"))}
    ids = [i for i in ids if i in pngs]; print("VinDr images :", len(ids))
    make_cache([pngs[i] for i in ids], f"{WORK}/cache_vindr.npy")
    pd.DataFrame({"image_id": ids}).to_csv(f"{WORK}/ext_vindr_meta.csv", index=False)
    V.drop(columns=[c for c in ("x_min", "y_min", "x_max", "y_max") if c in V.columns]).to_csv(f"{WORK}/ext_vindr_labels.csv", index=False)
    ext["vindr"] = (f"{WORK}/cache_vindr.npy", len(ids))
except Exception as e:
    print("VinDr ÉCHEC :", repr(e))
print({k: v[1] for k, v in ext.items()})
"""),
    code(r"""
RUNS = [f"{m}_s{s}" for m in ("frozen", "partial_k4", "partial_k8", "full") for s in (0, 1, 2)] + ["lora1e3_s0"] + \
       [f"lora5e4_s{s}" for s in (0, 1, 2)]
os.makedirs(f"{WORK}/ext", exist_ok=True); t0 = time.time()
for run in RUNS:
    model = load_model(run)
    if model is None:
        print("absent :", run); continue
    for name, (cache, n) in ext.items():
        z = predict(model, cache, n)
        np.save(f"{WORK}/ext/{name}__{run}.npy", z.astype(np.float32))
    print(run, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    del model; torch.cuda.empty_cache()
for f in glob.glob(f"{WORK}/cache_*.npy"):
    os.remove(f)
"""),
    code(r"""
# ---- Sanity check : randomisation en cascade (Adebayo et al. 2018) sur le modèle complet seed 0
from scipy.stats import spearmanr
from clearv2.xai import AttentionRecorder, explain, box_metrics
df = pd.read_csv(find_input("splits.csv")); cache = find_input("cache_64.npy" if TEST else "cache_256.npy")
test = df[df.split == "test"].reset_index(drop=True); pos = {n: i for i, n in enumerate(test.image)}
boxes = pd.read_csv(find_input("bboxes.csv")); boxes = boxes[(boxes.split == "test") & boxes.image.isin(pos)]
boxes = pd.concat([g.sample(min(len(g), 20), random_state=0) for _, g in boxes.groupby("label")]).reset_index(drop=True)
print("boîtes :", len(boxes))

def randomize_(mod):
    for name, p in mod.named_parameters(recurse=True):
        with torch.no_grad():
            if p.dim() > 1: nn.init.trunc_normal_(p, std=0.02)
            elif name.endswith("bias"): p.zero_()
            else: p.fill_(1.0)

base = load_model("full_s0")
xs = [CXRDataset(cache, [test.cache_row[pos[b.image]]], None, img_size, False)[0][None] for b in boxes.itertuples()]
def maps_of(model):
    rec = AttentionRecorder(model); out = {}
    for meth in ("chefer", "gradcam"):
        out[meth] = [np.asarray(explain(model, rec, x.to(device), DISEASES.index(b.label), meth)) for x, b in zip(xs, boxes.itertuples())]
    if hasattr(rec, "remove"): rec.remove()
    return out
ref = maps_of(base)
import copy
model = copy.deepcopy(base); levels = [("original", None), ("head", model.head)] + \
    [(f"block{12 - i}", model.backbone.blocks[11 - i]) for i in range(12)] + [("patch_embed", model.backbone.patch_embed)]
rows = []
for lvl, mod in levels:
    if mod is not None:
        randomize_(mod)
    cur = ref if mod is None else maps_of(model)
    for meth in ("chefer", "gradcam"):
        for k, b in enumerate(boxes.itertuples()):
            a, c = ref[meth][k].ravel(), cur[meth][k].ravel()
            rho = spearmanr(a, c).correlation if np.std(c) > 0 else 0.0
            bm = box_metrics(cur[meth][k], (b.x, b.y, b.w, b.h), img_size, BOX_SPACE)
            rows.append({"level": lvl, "method": meth, "label": b.label, "spearman": abs(rho), "hit": float(bm["hit"]),
                         "energy_in_box": bm["energy_in_box"]})
    print(lvl, flush=True)
san = pd.DataFrame(rows); san.to_csv(f"{WORK}/xai_sanity.csv", index=False)
print(san.groupby(["level", "method"], sort=False)[["spearman", "hit"]].mean().round(3))
print("Fichiers :", sorted(os.listdir(WORK)))
"""),
]

# =========================================================================== 08 / 09 : encodeurs de comparaison
def make_cmp_nb(title, intro, runs_code):
    nb = [dict(c) for c in NB02]
    nb[0] = md(f"""# CLEAR v2 · {title}
{intro}
Même protocole que 02 (split officiel, tête MLP, 224 px, augmentation, early stopping, LLRD) ; seul l'encodeur change.
La normalisation d'entrée propre à chaque encodeur est appliquée dans le modèle (`CXRModel.in_scale/in_shift`).""")
    nb[2] = code(runs_code)
    return nb


NB08 = make_cmp_nb("08 — Encodeurs de comparaison, représentations gelées",
                   """* **RAD-DINO** (Microsoft, ViT-B/14 DINOv2 pré-entraîné sur radiographies — inclut des images NIH, voir l'article)
* **DINOv3** ViT-B/16 (images naturelles, LVD-1689M)
* **BiomedCLIP** ViT-B/16 (PMC-15M, figures biomédicales)""", """
RUNS = [dict(mode="frozen", backbone=b, tag=f"{b}_frozen", seed=0) for b in ("raddino", "dinov3", "biomedclip")]
SEED = 0
""")
NB09 = make_cmp_nb("09 — RAD-DINO : même échelle de profondeur d'adaptation (seed 0)",
                   "Échelle complète LoRA / 4 derniers blocs / 8 derniers blocs / complet avec **RAD-DINO** comme encodeur.", """
RUNS = [dict(mode="partial", k=8, backbone="raddino", tag="raddino_partial_k8", seed=0),
        dict(mode="full", backbone="raddino", tag="raddino_full", seed=0),
        dict(mode="partial", k=4, backbone="raddino", tag="raddino_partial_k4", seed=0),
        dict(mode="lora", lora_rank=8, lr_lora=5e-4, backbone="raddino", tag="raddino_lora", seed=0)]
SEED = 0
""")

# =========================================================================== 06 : synthèse des seeds (CPU)
NB06 = [
    md("""# CLEAR v2 · 06 — Robustesse aux seeds et ensemble
Macro-AUROC test par configuration et par seed (0, 1, 2) → **moyenne ± écart-type** ; différence complet − 8 blocs
par seed ; **ensemble** des 3 seeds (moyenne des probabilités) avec IC bootstrap par patient."""),
    code(SETUP),
    code(r"""
from sklearn.metrics import roc_auc_score
from clearv2.metrics import load_probs, bootstrap_ci
files = sorted(set(glob.glob(os.path.join(INPUT, "**", "probs_test.csv"), recursive=True) +
                   glob.glob(os.path.join(WORK, "**", "probs_test.csv"), recursive=True)))
runs = {}
for f in files:
    name = os.path.basename(os.path.dirname(f))
    if name.startswith(("logreg", "xgboost", "lora")) or name in runs:
        continue
    runs[name] = load_probs(f, DISEASES)
def macro(y, p):
    return np.nanmean([roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1]) if 0 < y[:, j].sum() < len(y)])
rows = []
for name, (meta, y, z, p) in runs.items():
    cfg, seed = name.rsplit("_s", 1)
    rows.append({"config": cfg, "seed": int(seed), "macro_auroc": macro(y, p)})
per_seed = pd.DataFrame(rows).sort_values(["config", "seed"]); per_seed.to_csv(f"{WORK}/seeds_per_run.csv", index=False)
agg = per_seed.groupby("config").macro_auroc.agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
agg.to_csv(f"{WORK}/seeds_summary.csv"); print(per_seed.pivot(index="config", columns="seed", values="macro_auroc").round(4)); agg.round(4)
"""),
    code(r"""
# ensembles : moyenne des probabilités des seeds disponibles, IC bootstrap par patient
B = 200 if TEST else 1000
ens = []
for cfg in agg.index:
    names = [n for n in runs if n.rsplit("_s", 1)[0] == cfg]
    meta, y, _, _ = runs[names[0]]
    for n in names:                                               # mêmes images dans le même ordre
        assert (runs[n][0].image.to_numpy() == meta.image.to_numpy()).all()
    p = np.mean([runs[n][3] for n in names], 0)
    ci = bootstrap_ci(y, p, meta.patient.to_numpy(), DISEASES, n_boot=B)
    m = ci[ci.disease == "MACRO"].iloc[0]
    ens.append({"config": cfg, "n_seeds": len(names), "auroc": m.auroc, "auroc_lo": m.auroc_lo, "auroc_hi": m.auroc_hi})
ens = pd.DataFrame(ens); ens.to_csv(f"{WORK}/seeds_ensemble.csv", index=False)
d = per_seed.pivot(index="seed", columns="config", values="macro_auroc")
if {"full", "partial_k8"} <= set(d.columns):
    print("complet − 8 blocs par seed :", (d["full"] - d["partial_k8"]).round(4).to_dict())
ens.round(4)
"""),
]

NOTEBOOKS = {
    "clear-v2-01-preparation": (NB01, [NIH], [], False),
    "clear-v2-02-supervised": (NB02, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True),
    "clear-v2-02c-depth": (NB02C, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True),
    "clear-v2-02b-baselines": (NB02B, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation", f"{USER}/clear-v2-02-supervised"], True),
    "clear-v2-03-anomaly": (NB03, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True),
    "clear-v2-04-evaluation-xai": (NB04, [CODE_DATASET],
                                   [f"{USER}/clear-v2-01-preparation", f"{USER}/clear-v2-02-supervised",
                                    f"{USER}/clear-v2-02b-baselines", f"{USER}/clear-v2-02c-depth"], True),
}
NOTEBOOKS["clear-v2-02s1-seed1"] = (NB02S1, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True)
NOTEBOOKS["clear-v2-02s2-seed2"] = (NB02S2, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True)
NOTEBOOKS["clear-v2-05-xai-boxes"] = (NB05, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation", f"{USER}/clear-v2-02-supervised",
                                                            f"{USER}/clear-v2-02c-depth"], True)
NOTEBOOKS["clear-v2-05b-xai-best"] = (NB05B, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation", f"{USER}/clear-v2-02-supervised",
                                                            f"{USER}/clear-v2-02c-depth"], True)
NOTEBOOKS["clear-v2-07-external-sanity"] = (NB07, [CODE_DATASET, "snikhilrao/chexlocalize-dataset", "awsaf49/vinbigdata-512-image-dataset"],
    [f"{USER}/clear-v2-01-preparation", f"{USER}/clear-v2-02-supervised", f"{USER}/clear-v2-02c-depth", f"{USER}/clear-v2-02s1-seed1",
     f"{USER}/clear-v2-02s2-seed2", f"{USER}/clear-v2-02l2-lora-lr"], True)
# =========================================================================== 07b : test externe LoRA final (CPU, hors quota GPU)
NB07B = [
    md("""# CLEAR v2 · 07b — Test externe du LoRA final (adapter lr 5e-4, 3 seeds), inférence CPU
Même protocole que le notebook 07 (CheXpert valid+test frontales, VinDr-CXR train), sans le sanity check."""),
    NB07[1], NB07[2], NB07[3],
    code(r"""
torch.set_num_threads(os.cpu_count() or 4)
os.makedirs(f"{WORK}/ext", exist_ok=True); t0 = time.time()
for run in [f"lora5e4_s{s}" for s in (0, 1, 2)]:
    model = load_model(run)
    if model is None:
        print("absent :", run); continue
    for name, (cache, n) in ext.items():
        z = predict(model, cache, n, bs=64)
        np.save(f"{WORK}/ext/{name}__{run}.npy", z.astype(np.float32))
        print(run, name, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    del model
for f in glob.glob(f"{WORK}/cache_*.npy"):
    os.remove(f)
print("Fichiers :", sorted(os.listdir(f"{WORK}/ext")))
"""),
]
NOTEBOOKS["clear-v2-07b-external-lora"] = (NB07B, [CODE_DATASET, "snikhilrao/chexlocalize-dataset", "awsaf49/vinbigdata-512-image-dataset"],
    [f"{USER}/clear-v2-01-preparation", f"{USER}/clear-v2-02l1-lora"], False)

NOTEBOOKS["clear-v2-08-encoders-frozen"] = (NB08, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True)
NOTEBOOKS["clear-v2-09-raddino-depth"] = (NB09, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True)
NOTEBOOKS["clear-v2-06-seeds"] = (NB06, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation", f"{USER}/clear-v2-02-supervised",
                                                        f"{USER}/clear-v2-02c-depth", f"{USER}/clear-v2-02s1-seed1",
                                                        f"{USER}/clear-v2-02s2-seed2"], False)
NOTEBOOKS["clear-v2-02l1-lora"] = (NB02L1, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True)
NOTEBOOKS["clear-v2-02l2-lora-lr"] = (NB02L2, [CODE_DATASET], [f"{USER}/clear-v2-01-preparation"], True)
# 01 a aussi besoin du code
NOTEBOOKS["clear-v2-01-preparation"] = (NB01, [NIH, CODE_DATASET], [], False)


def build():
    for slug, (cells, datasets, kernels, gpu) in NOTEBOOKS.items():
        d = ROOT / "kernels" / slug
        d.mkdir(parents=True, exist_ok=True)
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        (d / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        meta = {"id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
                "enable_internet": True, "dataset_sources": datasets, "kernel_sources": kernels, "competition_sources": []}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("écrit", d)


if __name__ == "__main__":
    build()
