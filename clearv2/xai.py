"""Explicabilité moderne pour ViT + évaluation quantitative (fidélité et localisation).

Méthodes : Grad-CAM (référence), attribution Transformer de Chefer et al. (2021), Attention Rollout,
Integrated Gradients, carte aléatoire (ligne du hasard).
Évaluation : courbes de suppression / insertion (remplissage par flou, pas par une couleur fixe)
et localisation par rapport aux boîtes des radiologues (pointing game, énergie dans la boîte).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class AttentionRecorder:
    """Désactive l'attention fusionnée et enregistre les cartes d'attention + leurs gradients."""

    def __init__(self, model):
        self.model, self.attn, self.hooks = model, [], []
        for blk in model.backbone.blocks:
            blk.attn.fused_attn = False
            self.hooks.append(blk.attn.attn_drop.register_forward_hook(self._hook))
        self.hooks.append(model.backbone.blocks[-1].register_forward_hook(self._tok_hook))

    def _hook(self, _m, _i, out):
        if out.requires_grad:
            out.retain_grad()
        self.attn.append(out)

    def _tok_hook(self, _m, _i, out):
        if out.requires_grad:
            out.retain_grad()
        self.tokens = out

    def run(self, x, cls: int):
        self.attn = []
        self.model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)
        logit = self.model(x)[:, cls].sum()
        logit.backward()
        return torch.sigmoid(logit.detach()).item()

    def remove(self):
        for h in self.hooks:
            h.remove()


def _readout(R: torch.Tensor, prefix: int) -> torch.Tensor:
    # la tête lit le CLS ET la moyenne des patchs : on agrège les deux lignes de pertinence
    return 0.5 * R[0, prefix:] + 0.5 * R[prefix:, prefix:].mean(0)


def explain(model, rec: AttentionRecorder, x: torch.Tensor, cls: int, method: str, ig_steps: int = 24) -> np.ndarray:
    """x : (1,3,H,W). Renvoie une carte (gh, gw) normalisée dans [0,1]."""
    gh, gw = model.grid
    p = model.num_prefix
    model.eval()
    if method == "random":
        m = torch.rand(gh * gw)
    elif method == "ig":
        base = blur(x)
        alphas = torch.linspace(1.0 / ig_steps, 1.0, ig_steps, device=x.device)
        grads = torch.zeros_like(x)
        for a in alphas:
            xi = (base + a * (x - base)).requires_grad_(True)
            model.zero_grad(set_to_none=True)
            model(xi)[:, cls].sum().backward()
            grads += xi.grad
        attr = ((x - base) * grads / ig_steps).abs().sum(1, keepdim=True)
        m = F.adaptive_avg_pool2d(attr, (gh, gw)).flatten()
    else:
        rec.run(x, cls)
        if method == "gradcam":
            t, g = rec.tokens[0, p:], rec.tokens.grad[0, p:]
            m = F.relu((t * g.mean(0)).sum(-1))
        else:
            T = rec.attn[0].shape[-1]
            R = torch.eye(T, device=x.device)
            for A in rec.attn:
                if method == "chefer":
                    Abar = (A.grad[0] * A[0]).clamp(min=0).mean(0)
                    R = R + Abar @ R
                elif method == "rollout":
                    Abar = A[0].mean(0)
                    Abar = 0.5 * Abar + 0.5 * torch.eye(T, device=x.device)
                    R = (Abar / Abar.sum(-1, keepdim=True)) @ R
                else:
                    raise ValueError(method)
            m = _readout(R, p)
    m = m.detach().float().reshape(gh, gw)
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m.cpu().numpy()


def blur(x: torch.Tensor, k: int = 31, sigma: float = 10.0) -> torch.Tensor:
    ax = torch.arange(k, device=x.device) - k // 2
    g = torch.exp(-(ax.float() ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, 1, k)
    c = x.shape[1]
    y = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.expand(c, 1, 1, k), groups=c)
    return F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), g.transpose(-1, -2).expand(c, 1, k, 1), groups=c)


@torch.no_grad()
def deletion_insertion(model, x, cls, patch_map: np.ndarray, fractions=(0, .05, .1, .2, .3, .4, .5)) -> tuple[np.ndarray, np.ndarray]:
    """Supprime (ou insère) les patchs les plus importants d'abord. Renvoie les probabilités pour chaque fraction."""
    gh, gw = patch_map.shape
    H, W = x.shape[-2:]
    order = np.argsort(-patch_map.ravel())
    xb = blur(x)
    dels, inss = [], []
    for f in fractions:
        m = torch.zeros(gh * gw, device=x.device)
        m[torch.as_tensor(order[: int(round(f * gh * gw))], device=x.device)] = 1
        m = F.interpolate(m.view(1, 1, gh, gw), size=(H, W), mode="nearest")
        dels.append(x * (1 - m) + xb * m)
        inss.append(xb * (1 - m) + x * m)
    batch = torch.cat(dels + inss)
    p = torch.sigmoid(model(batch)[:, cls]).float().cpu().numpy()
    return p[: len(fractions)], p[len(fractions):]


def auc_curve(fractions, values) -> float:
    return float(np.trapezoid(values, fractions) / (fractions[-1] - fractions[0]))


# ----------------------------------------------------------------------------- localisation
def box_metrics(patch_map: np.ndarray, box_xywh, img_size: int, orig_wh=(1024, 1024)) -> dict:
    """Carte (gh,gw) agrandie à img_size ; boîte NIH en pixels de l'image d'origine."""
    up = F.interpolate(torch.tensor(patch_map)[None, None].float(), size=(img_size, img_size), mode="bilinear",
                       align_corners=False)[0, 0].numpy()
    sx, sy = img_size / orig_wh[0], img_size / orig_wh[1]
    x, y, w, h = box_xywh
    x0, y0 = int(max(0, np.floor(x * sx))), int(max(0, np.floor(y * sy)))
    x1, y1 = int(min(img_size, np.ceil((x + w) * sx))), int(min(img_size, np.ceil((y + h) * sy)))
    inside = np.zeros_like(up, dtype=bool)
    inside[y0:y1, x0:x1] = True
    iy, ix = np.unravel_index(np.argmax(up), up.shape)
    pos = up.clip(min=0)
    return {"hit": bool(inside[iy, ix]), "energy_in_box": float(pos[inside].sum() / (pos.sum() + 1e-8)),
            "box_area_frac": float(inside.mean())}
