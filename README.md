# CLEAR v2 — How deep should we fine-tune a DINOv2 ViT on chest X-rays?

Code, notebooks, per-image predictions and result tables for the paper

> **How deep should we fine-tune? Adaptation depth, calibration, alert burden and box-level explainability of a DINOv2 vision transformer on the official ChestX-ray14 split.**
> I. Rejeb, J. Ben Belgacem, R. Naily, M. Zaied. *Submitted to Computers in Biology and Medicine*, 2026.

## Main results (official NIH ChestX-ray14 test split, 25,596 images, 3 seeds)

| Regime | Trainable params | Macro AUROC | 3-seed ensemble |
|---|---:|---:|---:|
| Logistic regression (frozen features) | 0.02 M | 0.748 | – |
| XGBoost (frozen features) | – | 0.721 | – |
| Frozen encoder + MLP head | 0.80 M | 0.757 ± 0.001 | 0.760 |
| LoRA r = 8 (adapter lr 5e-4) | 1.24 M | 0.815 ± 0.001 | 0.821 |
| Last 4 of 12 blocks | 29.2 M | 0.811 ± 0.001 | 0.819 |
| Last 8 of 12 blocks | 57.5 M | 0.817 ± 0.002 | 0.824 |
| Full fine-tuning | 86.5 M | 0.817 ± 0.001 | 0.824 |

* Last 8 blocks and LoRA are equivalent to full fine-tuning within ±0.005 AUROC (TOST).
* External testing without retraining: full fine-tuning reaches 0.835 on CheXpert (8 findings) and 0.913 on VinDr-CXR (9 findings).
* Chefer relevance hits 59.1 % of the 984 expert boxes; attention rollout is at chance level (4.5 % vs 4.9 % for a random map).
* Pneumothorax: AUROC 0.918 when positives have a chest drain vs 0.818 without (shortcut audit with NEATX labels).

## Repository layout

```
clearv2/          Python package: data loading, model (DINOv2 + head, LoRA, partial FT,
                  comparator encoders), training loop, metrics, XAI, anomaly baseline
notebooks/        The Kaggle notebooks that produced every result (run in numeric order)
tools/            Local analysis: tables, figures, TOST, decision curves, drain audit,
                  external evaluation; build_notebooks.py regenerates the notebooks
results/
  tables/         All result tables of the paper (CSV)
  figures/        All figures of the paper (PDF)
  predictions/
    nih_test/     Per-image test labels, logits and probabilities for every run (CSV.gz)
    external/     Logits on CheXpert and VinDr-CXR (.npy, row order in *_meta.csv)
```

Run names: `frozen`, `lora` (adapter lr 5e-4), `partial_k4`, `partial_k8`, `full`, each with seeds `_s0`–`_s2`;
`loralrd_s0` = first LoRA run with the shared encoder learning rate, `lora1e3_s0` = adapter lr 1e-3 (sensitivity runs);
`logreg_s0`, `xgboost_s0` = classical classifiers on frozen features.

## Reproducing

1. **Data.** NIH ChestX-ray14 (Kaggle dataset `nih-chest-xrays/data`). External sets: CheXpert validation/test as
   distributed with CheXlocalize, and VinDr-CXR. Drain labels: NEATX (Zenodo, doi:10.5281/zenodo.14944064).
   No image data are redistributed here.
2. **Training and inference** were run on Kaggle (2 × NVIDIA T4). Upload `clearv2/` as a Kaggle dataset, then run the
   notebooks in `notebooks/` in numeric order (01 preparation → 02* training → 04/05 evaluation and XAI → 07 external).
   `python tools/build_notebooks.py` regenerates them.
3. **Analysis.** With the notebook outputs downloaded into `_kaggle_logs/<notebook>/`, run
   `python tools/make_figures.py`, `tools/make_figures_extra.py`, `tools/extra_stats.py`, `tools/drain_audit.py` and
   `tools/external_eval.py`. The tables in `results/tables/` were produced this way.

Protocol: official patient-wise split, validation = 10 % of training patients (seed 42), all thresholds and
temperatures fitted on validation only, patient-level bootstrap (1,000 resamples) for every interval.

## Requirements

Python ≥ 3.11, PyTorch ≥ 2.4, timm ≥ 1.0.15, scikit-learn, XGBoost, pandas, NumPy, SciPy, matplotlib
(see `requirements.txt`).

## Citation

See `CITATION.cff`. Please also cite NIH ChestX-ray14, DINOv2 and the external datasets.

## Licence

Code: MIT (see `LICENSE`). Predictions and tables: CC BY 4.0. The datasets keep their own licences.
