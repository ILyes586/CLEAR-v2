"""Modèle : encodeur DINOv2 (ViT-B/14 + registres) + tête MLP GELU ; stratégies de fine-tuning."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

BACKBONE = "vit_base_patch14_reg4_dinov2.lvd142m"  # pré-entraîné sur images naturelles : aucune image NIH vue


# ----------------------------------------------------------------------------- encodeurs de comparaison
# nom court -> (architecture timm, source des poids, moyenne, écart-type de l'entraînement d'origine)
EXTRA_BACKBONES = {
    "raddino": ("vit_base_patch14_dinov2", ("microsoft/rad-dino", "backbone_compatible.safetensors"), (0.5307,) * 3, (0.2583,) * 3),
    "biomedclip": ("vit_base_patch16_224", ("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", "open_clip_pytorch_model.bin"),
                   (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    "dinov3": ("vit_base_patch16_dinov3.lvd1689m", None, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def create_backbone(name: str, pretrained: bool, img_size: int, drop_path: float):
    """Encodeur timm ; RAD-DINO et BiomedCLIP chargés depuis leurs poids HuggingFace (format timm / open_clip)."""
    import timm
    if name not in EXTRA_BACKBONES:
        return timm.create_model(name, pretrained=pretrained, num_classes=0, img_size=img_size, drop_path_rate=drop_path), IMAGENET
    arch, src, mean, std = EXTRA_BACKBONES[name]
    if src is None:
        return timm.create_model(arch, pretrained=pretrained, num_classes=0, img_size=img_size, drop_path_rate=drop_path), (mean, std)
    m = timm.create_model(arch, pretrained=False, num_classes=0, img_size=img_size, drop_path_rate=drop_path)
    if pretrained:
        from huggingface_hub import hf_hub_download
        f = hf_hub_download(*src)
        if f.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(f)
        else:
            sd = torch.load(f, map_location="cpu")
            sd = {k[len("visual.trunk."):]: v for k, v in sd.items() if k.startswith("visual.trunk.")}
        sd.pop("mask_token", None)
        from timm.layers import resample_abs_pos_embed
        if sd["pos_embed"].shape != m.pos_embed.shape:
            sd["pos_embed"] = resample_abs_pos_embed(sd["pos_embed"], new_size=m.patch_embed.grid_size,
                                                     num_prefix_tokens=m.num_prefix_tokens)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith("head")]
        assert not missing and not unexpected, (missing, unexpected)
    return m, (mean, std)


class LoRALinear(nn.Module):
    """y = W x + (alpha/r) B A x  — seuls A et B sont entraînés."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


class CXRModel(nn.Module):
    def __init__(self, n_classes: int = 14, img_size: int = 224, backbone: str = BACKBONE,
                 pretrained: bool = True, drop_path: float = 0.1, pooling: str = "cls+mean"):
        super().__init__()
        self.backbone, (mean, std) = create_backbone(backbone, pretrained, img_size, drop_path)
        # les images arrivent normalisées ImageNet ; on les ramène à la normalisation propre à l'encodeur
        mi, si = torch.tensor(IMAGENET[0]).view(1, 3, 1, 1), torch.tensor(IMAGENET[1]).view(1, 3, 1, 1)
        mt, st = torch.tensor(mean).view(1, 3, 1, 1), torch.tensor(std).view(1, 3, 1, 1)
        self.register_buffer("in_scale", si / st, persistent=False)
        self.register_buffer("in_shift", (mi - mt) / st, persistent=False)
        self.pooling = pooling
        c = self.backbone.num_features
        in_dim = 2 * c if pooling == "cls+mean" else c
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, 512), nn.GELU(), nn.Dropout(0.2), nn.Linear(512, n_classes),
        )
        self.frozen_blocks: list[nn.Module] = []

    @property
    def num_prefix(self) -> int:
        return self.backbone.num_prefix_tokens

    @property
    def grid(self) -> tuple[int, int]:
        return tuple(self.backbone.patch_embed.grid_size)

    def tokens(self, x):
        return self.backbone.forward_features(x * self.in_scale + self.in_shift)  # (B, prefix + N, C), déjà normalisés

    def pool(self, t):
        cls = t[:, 0]
        if self.pooling == "cls":
            return cls
        return torch.cat([cls, t[:, self.num_prefix:].mean(1)], dim=1)  # CLS + moyenne des patchs

    def features(self, x):
        return self.pool(self.tokens(x))

    def forward(self, x):
        return self.head(self.features(x))

    def train(self, mode: bool = True):
        super().train(mode)
        for b in self.frozen_blocks:  # pas de dropout / stochastic depth dans les blocs gelés
            b.eval()
        return self


def setup_finetuning(model: CXRModel, mode: str, k: int = 4, lora_rank: int = 8) -> dict:
    """mode : 'frozen' (tête seule), 'partial' (k derniers blocs), 'full', 'lora'."""
    bb = model.backbone
    for p in bb.parameters():
        p.requires_grad = False
    blocks = list(bb.blocks)
    depth = len(blocks)
    if mode == "partial":
        for b in blocks[depth - k:]:
            for p in b.parameters():
                p.requires_grad = True
        for p in bb.norm.parameters():
            p.requires_grad = k > 0
        model.frozen_blocks = blocks[: depth - k]
    elif mode == "full":
        for p in bb.parameters():
            p.requires_grad = True
        model.frozen_blocks = []
    elif mode == "lora":
        for b in blocks:
            b.attn.qkv = LoRALinear(b.attn.qkv, r=lora_rank, alpha=2 * lora_rank)
            b.attn.proj = LoRALinear(b.attn.proj, r=lora_rank, alpha=2 * lora_rank)
        model.frozen_blocks = []
    elif mode == "frozen":
        model.frozen_blocks = blocks
    else:
        raise ValueError(mode)
    for p in model.head.parameters():
        p.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return {"mode": mode, "k": k if mode == "partial" else None, "lora_rank": lora_rank if mode == "lora" else None,
            "trainable_params": int(n_train), "total_params": int(n_total)}


def _layer_id(name: str, depth: int) -> int:
    if name.startswith("backbone.blocks."):
        return int(name.split(".")[2]) + 1
    if name.startswith("backbone.norm"):
        return depth
    return 0  # patch_embed, pos_embed, tokens


def _is_lora(name: str) -> bool:
    return name.endswith(".A") or name.endswith(".B")


def param_groups(model: CXRModel, lr_head: float, lr_backbone: float, llrd: float, wd: float,
                 lr_lora: float | None = None):
    """AdamW avec layer-wise LR decay : lr(bloc i) = lr_backbone * llrd^(depth - i).
    Si lr_lora est donné, les matrices LoRA (A, B) ont ce lr constant, sans LLRD (recette PEFT usuelle)."""
    depth = len(model.backbone.blocks)
    groups: dict[tuple, dict] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = p.ndim == 1 or name.endswith(".bias") or ".A" in name[-2:] or ".B" in name[-2:]
        if name.startswith("head."):
            lr = lr_head
        elif lr_lora is not None and _is_lora(name):
            lr = lr_lora
        else:
            lr = lr_backbone * (llrd ** (depth - _layer_id(name, depth)))
        key = (lr, no_wd)
        g = groups.setdefault(key, {"params": [], "lr": lr, "weight_decay": 0.0 if no_wd else wd})
        g["params"].append(p)
    return list(groups.values())
