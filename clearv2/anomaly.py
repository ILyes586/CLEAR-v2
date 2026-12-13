"""Détection d'anomalies non supervisée : appris UNIQUEMENT sur des radiographies normales.

Deux scoreurs sur les patchs gelés de DINOv2 (aucun entraînement du réseau) :
  * PaDiM  : une gaussienne par position de patch (et par incidence PA/AP) -> distance de Mahalanobis
  * kNN    : banque de patchs normaux (type PatchCore) -> distance au plus proche voisin
La carte d'anomalie EST la décision : chaque patch reçoit un score, le score image = moyenne des 3 patchs max.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import CXRDataset


def random_projection(c: int, d: int = 128, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(c, d, generator=g) / np.sqrt(d)


@torch.no_grad()
def patch_features(model, cache, rows, img_size, proj: torch.Tensor, device, bs=128, workers=4, amp=True,
                   layers: list[int] | None = None, neighborhood: bool = False) -> np.ndarray:
    """(N, n_patchs, d) float16 : tokens de patch projetés aléatoirement en d dimensions.
    layers : blocs intermédiaires concaténés (ex. [5, 8]), plus « bas niveau » que la dernière couche (comme PatchCore) ;
    neighborhood : moyenne 3x3 des patchs voisins (contexte local)."""
    import torch.nn.functional as F
    model.eval()
    dl = DataLoader(CXRDataset(cache, rows, None, img_size, False), batch_size=bs, num_workers=workers,
                    pin_memory=device.type == "cuda")
    P = proj.to(device)
    gh, gw = model.grid
    out = []
    for x in dl:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            if layers:
                t = torch.cat(model.backbone.forward_intermediates(x.to(device), indices=layers, norm=True,
                                                                   output_fmt="NLC", intermediates_only=True), -1)
            else:
                t = model.tokens(x.to(device))[:, model.num_prefix:]
        t = t.float()
        if neighborhood:
            b, n, c = t.shape
            g = t.transpose(1, 2).reshape(b, c, gh, gw)
            t = F.avg_pool2d(g, 3, stride=1, padding=1, count_include_pad=False).reshape(b, c, n).transpose(1, 2)
        out.append((t @ P).half().cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- PaDiM
def fit_padim(feats: np.ndarray, shrink: float = 0.01, chunk: int = 1000) -> dict:
    """feats (N, P, d) de normaux -> moyenne (P,d) et inverse de covariance (P,d,d), régularisée.
    Sommes accumulées par blocs en float64 : mémoire constante même pour 20 000 images."""
    n, P, d = feats.shape
    s1 = torch.zeros(P, d, dtype=torch.float64)
    s2 = torch.zeros(P, d, d, dtype=torch.float64)
    for i in range(0, n, chunk):
        x = torch.tensor(feats[i:i + chunk], dtype=torch.float64)
        s1 += x.sum(0)
        s2 += torch.einsum("npi,npj->pij", x, x)
    mu = s1 / n
    cov = (s2 - n * torch.einsum("pi,pj->pij", mu, mu)) / max(n - 1, 1)
    tr = torch.diagonal(cov, dim1=-2, dim2=-1).mean(-1)[:, None, None]
    cov = (1 - shrink) * cov + shrink * tr * torch.eye(d, dtype=torch.float64)
    return {"mu": mu.float(), "inv": torch.linalg.inv(cov).float()}


def score_padim(feats: np.ndarray, stats: dict, bs: int = 512) -> np.ndarray:
    out = []
    mu, inv = stats["mu"], stats["inv"]
    for i in range(0, len(feats), bs):
        x = torch.tensor(feats[i:i + bs], dtype=torch.float32) - mu
        out.append(torch.sqrt(torch.einsum("npi,pij,npj->np", x, inv, x).clamp_min(0)).numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- kNN (PatchCore simplifié)
def build_bank(feats: np.ndarray, n_bank: int = 100_000, seed: int = 0) -> torch.Tensor:
    flat = feats.reshape(-1, feats.shape[-1])
    idx = np.random.default_rng(seed).choice(len(flat), size=min(n_bank, len(flat)), replace=False)
    return torch.tensor(flat[idx], dtype=torch.float32)


def score_knn(feats: np.ndarray, bank: torch.Tensor, device, bs: int = 32) -> np.ndarray:
    B = bank.to(device).half() if device.type == "cuda" else bank.to(device)
    out = []
    for i in range(0, len(feats), bs):
        q = torch.tensor(feats[i:i + bs], device=device)
        q = q if device.type == "cuda" else q.float()
        n, p, d = q.shape
        dist = torch.cdist(q.reshape(-1, d), B).min(1).values.float().reshape(n, p)
        out.append(dist.cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- scores et cartes
def image_score(patch_scores: np.ndarray, top: int = 3) -> np.ndarray:
    return np.sort(patch_scores, axis=1)[:, -top:].mean(1)


def to_maps(patch_scores: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    return patch_scores.reshape(len(patch_scores), *grid)


def fit_by_view(feats: np.ndarray, views: np.ndarray, min_n: int = 50, **kw) -> dict:
    """Une gaussienne par incidence (PA / AP) : la variabilité normale n'est pas la même."""
    stats = {v: fit_padim(feats[views == v], **kw) for v in np.unique(views) if (views == v).sum() >= min_n}
    stats["ALL"] = fit_padim(feats, **kw)  # repli pour une incidence trop rare
    return stats


def score_by_view(feats: np.ndarray, views: np.ndarray, stats_by_view: dict) -> np.ndarray:
    out = np.zeros(feats.shape[:2], dtype=np.float32)
    for v in np.unique(views):
        m = views == v
        out[m] = score_padim(feats[m], stats_by_view.get(v, stats_by_view["ALL"]))
    return out
