"""Entraînement supervisé multi-label + export des probabilités image par image."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import DISEASES, CXRDataset
from .metrics import per_class, save_probs
from .model import BACKBONE, CXRModel, param_groups, setup_finetuning

DEFAULTS = dict(
    mode="partial", k=4, lora_rank=8, img_size=224, epochs=15, batch_size=64, lr_head=1e-3, lr_backbone=5e-5, lr_lora=None,
    llrd=0.75, wd=0.05, warmup_epochs=1, patience=3, num_workers=4, amp=True, seed=0, pretrained=True,
    drop_path=0.1, max_train=None, head_epochs=60, backbone=BACKBONE,
)


def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loader(cache, rows, labels, img_size, train, bs, workers, shuffle):
    ds = CXRDataset(cache, rows, labels, img_size, train)
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      drop_last=train, persistent_workers=False)


@torch.no_grad()
def predict(net, loader, device, amp=True, fn=None) -> np.ndarray:
    net.eval()
    out = []
    for batch in loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            o = (fn or net)(x.to(device, non_blocking=True))
        out.append(o.float().cpu().numpy())
    return np.concatenate(out)


def extract_features(model: CXRModel, cache, rows, img_size, device, bs=128, workers=4, amp=True) -> np.ndarray:
    """Représentations gelées (CLS + moyenne des patchs) : tête linéaire, régression logistique, XGBoost."""
    loader = _loader(cache, rows, None, img_size, False, bs, workers, False)
    net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    return predict(net, loader, device, amp, fn=lambda x: (net.module if hasattr(net, "module") else net).features(x))


def _macro_auc(y, logits):
    return float(per_class(y, logits, DISEASES)["auroc"].mean())


def run_training(cfg: dict, df: pd.DataFrame, cache_path, out_dir) -> dict:
    """df : une ligne par image (colonnes split, cache_row, 14 maladies, métadonnées)."""
    cfg = {**DEFAULTS, **cfg}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = df[df["split"] == "train"]
    if cfg["max_train"]:
        tr = tr.sample(n=min(cfg["max_train"], len(tr)), random_state=cfg["seed"])
    va, te = df[df["split"] == "val"], df[df["split"] == "test"]
    Y = lambda d: d[DISEASES].to_numpy(np.float32)

    model = CXRModel(len(DISEASES), cfg["img_size"], backbone=cfg["backbone"], pretrained=cfg["pretrained"], drop_path=cfg["drop_path"])
    info = setup_finetuning(model, cfg["mode"], cfg["k"], cfg["lora_rank"])
    model.to(device)
    print(f"[{cfg['mode']}] paramètres entraînables : {info['trainable_params']:,} / {info['total_params']:,}")
    t0 = time.time()
    history = []

    if cfg["mode"] == "frozen":
        # 1) représentations gelées une seule fois, 2) tête entraînée sur ces vecteurs
        feats = {n: extract_features(model, cache_path, d["cache_row"].to_numpy(), cfg["img_size"], device,
                                     workers=cfg["num_workers"], amp=cfg["amp"]) for n, d in (("train", tr), ("val", va), ("test", te))}
        np.savez_compressed(out / "features.npz", **feats)
        head = model.head
        opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr_head"], weight_decay=cfg["wd"])
        Xtr, ytr = torch.tensor(feats["train"]).to(device), torch.tensor(Y(tr)).to(device)
        Xva = torch.tensor(feats["val"]).to(device)
        best, best_state, bad = -1, None, 0
        g = torch.Generator(device="cpu").manual_seed(cfg["seed"])
        for ep in range(cfg["head_epochs"]):
            head.train()
            perm = torch.randperm(len(Xtr), generator=g)
            for i in range(0, len(perm), 512):
                b = perm[i:i + 512].to(device)
                loss = nn.functional.binary_cross_entropy_with_logits(head(Xtr[b]), ytr[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                auc = _macro_auc(Y(va), head(Xva).cpu().numpy())
            history.append({"epoch": ep + 1, "train_loss": float(loss), "val_macro_auroc": auc})
            if auc > best + 1e-4:
                best, bad, best_state = auc, 0, {k: v.detach().clone() for k, v in head.state_dict().items()}
            else:
                bad += 1
                if bad >= 2 * cfg["patience"]:
                    break
        head.load_state_dict(best_state)
        head.eval()
        with torch.no_grad():
            logits = {n: head(torch.tensor(feats[n]).to(device)).cpu().numpy() for n in ("val", "test")}
    else:
        net = nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
        tl = _loader(cache_path, tr["cache_row"].to_numpy(), Y(tr), cfg["img_size"], True, cfg["batch_size"], cfg["num_workers"], True)
        vl = _loader(cache_path, va["cache_row"].to_numpy(), Y(va), cfg["img_size"], False, cfg["batch_size"] * 2, cfg["num_workers"], False)
        opt = torch.optim.AdamW(param_groups(model, cfg["lr_head"], cfg["lr_backbone"], cfg["llrd"], cfg["wd"], cfg["lr_lora"]))
        steps = cfg["epochs"] * len(tl)
        warm = cfg["warmup_epochs"] * len(tl)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
        scaler = torch.amp.GradScaler(enabled=cfg["amp"] and device.type == "cuda")
        trainable = [p for p in model.parameters() if p.requires_grad]
        best, bad, start = -1, 0, 0
        ck = out / "last.pt"  # per-epoch checkpoint: an interrupted run (e.g. Colab) resumes after the last epoch
        if ck.exists():
            c = torch.load(ck, map_location=device, weights_only=False)
            model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
            scaler.load_state_dict(c["scaler"]); torch.set_rng_state(c["rng"])
            if torch.cuda.is_available() and c.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(c["cuda_rng"])
            best, bad, start, history = c["best"], c["bad"], c["epoch"], c["history"]
            t0 -= c["minutes"] * 60
            print(f"  resumed after epoch {start} (best val {best:.4f})", flush=True)
        for ep in range(start, cfg["epochs"]):
            if bad >= cfg["patience"]:
                break
            net.train()
            tot, n = 0.0, 0
            for x, y in tl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=cfg["amp"] and device.type == "cuda"):
                    loss = nn.functional.binary_cross_entropy_with_logits(net(x).float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += float(loss) * len(x)
                n += len(x)
            auc = _macro_auc(Y(va), predict(net, vl, device, cfg["amp"]))
            history.append({"epoch": ep + 1, "train_loss": tot / max(n, 1), "val_macro_auroc": auc,
                            "minutes": (time.time() - t0) / 60})
            print(f"  epoch {ep + 1}: loss {tot / max(n, 1):.4f}  val macro-AUROC {auc:.4f}", flush=True)
            if auc > best + 1e-4:
                best, bad = auc, 0
                torch.save({k: v for k, v in model.state_dict().items()}, out / "best.pt")
            else:
                bad += 1
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                        "best": best, "bad": bad, "epoch": ep + 1, "history": history,
                        "minutes": (time.time() - t0) / 60}, out / "last.tmp")
            os.replace(out / "last.tmp", ck)
            if bad >= cfg["patience"]:
                print("  arrêt anticipé")
                break
        model.load_state_dict(torch.load(out / "best.pt", map_location=device))
        ck.unlink(missing_ok=True)
        logits = {}
        for name, d in (("val", va), ("test", te)):
            dl = _loader(cache_path, d["cache_row"].to_numpy(), Y(d), cfg["img_size"], False, cfg["batch_size"] * 2, cfg["num_workers"], False)
            logits[name] = predict(net, dl, device, cfg["amp"])

    minutes = (time.time() - t0) / 60
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    res = {}
    for name, d in (("val", va), ("test", te)):
        save_probs(out / f"probs_{name}.csv", d, Y(d), logits[name], DISEASES)
        res[f"{name}_macro_auroc"] = _macro_auc(Y(d), logits[name])
    info.update(cfg=cfg, minutes=minutes, best_val_macro_auroc=max(h["val_macro_auroc"] for h in history), **res,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                n_gpus=torch.cuda.device_count(), torch=torch.__version__)
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    import gc
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Terminé en {minutes:.1f} min  |  val {res['val_macro_auroc']:.4f}  test {res['test_macro_auroc']:.4f}")
    return info
