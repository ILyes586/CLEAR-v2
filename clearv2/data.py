"""Données NIH ChestX-ray14 : métadonnées, split officiel, cache d'images, Dataset PyTorch."""
from __future__ import annotations

import glob
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

DISEASES = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis",
    "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax",
]
# BBox_List_2017.csv écrit "Infiltrate" au lieu de "Infiltration"
BBOX_NAME_FIX = {"Infiltrate": "Infiltration"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- fichiers NIH
def find_nih_root(base: str = "/kaggle/input") -> Path:
    for pat in ("Data_Entry_2017.csv", "*/Data_Entry_2017.csv", "*/*/Data_Entry_2017.csv", "*/*/*/Data_Entry_2017.csv"):
        hits = glob.glob(os.path.join(base, pat))
        if hits:
            return Path(hits[0]).parent
    raise FileNotFoundError(f"Data_Entry_2017.csv introuvable sous {base}")


def find_file(root: Path, name: str) -> Path | None:
    for pat in (name, f"*/{name}", f"*/*/{name}"):
        hits = glob.glob(str(root / pat))
        if hits:
            return Path(hits[0])
    return None


def index_images(root: Path) -> dict[str, str]:
    paths = glob.glob(str(root / "images*" / "images" / "*.png")) or glob.glob(str(root / "**" / "*.png"), recursive=True)
    return {os.path.basename(p): p for p in paths}


def load_metadata(root: Path) -> pd.DataFrame:
    raw = pd.read_csv(root / "Data_Entry_2017.csv")
    df = pd.DataFrame({
        "image": raw["Image Index"].astype(str),
        "findings": raw["Finding Labels"].fillna("").astype(str),
        "followup": raw["Follow-up #"].astype(int),
        "patient": raw["Patient ID"].astype(int),
        "age": pd.to_numeric(raw["Patient Age"], errors="coerce"),
        "sex": raw["Patient Gender"].astype(str),
        "view": raw["View Position"].astype(str),
        "orig_w": pd.to_numeric(raw.get("OriginalImage[Width", np.nan), errors="coerce"),
        "orig_h": pd.to_numeric(raw.get("Height]", np.nan), errors="coerce"),
    })
    df.loc[(df["age"] <= 0) | (df["age"] > 100), "age"] = np.nan  # âges impossibles (ex. 412 ans)
    lab = df["findings"].str.split("|")
    for d in DISEASES:
        df[d] = lab.apply(lambda fs, d=d: int(d in fs)).astype(np.uint8)
    df["normal"] = (df["findings"] == "No Finding").astype(np.uint8)
    return df


def official_split(df: pd.DataFrame, root: Path, val_frac: float = 0.1, seed: int = 42) -> pd.DataFrame:
    """Split officiel NIH : test = test_list.txt ; validation = val_frac des PATIENTS de train_val_list."""
    tv, te = find_file(root, "train_val_list.txt"), find_file(root, "test_list.txt")
    if tv is None or te is None:
        raise FileNotFoundError("train_val_list.txt / test_list.txt introuvables : split officiel impossible")
    test_names = set(te.read_text().split())
    trainval_names = set(tv.read_text().split())
    df = df.copy()
    df["split"] = np.where(df["image"].isin(test_names), "test", np.where(df["image"].isin(trainval_names), "trainval", "none"))
    rng = np.random.default_rng(seed)
    tv_patients = np.array(sorted(df.loc[df["split"] == "trainval", "patient"].unique()))
    n_val = int(round(val_frac * len(tv_patients)))
    val_patients = set(rng.choice(tv_patients, size=n_val, replace=False).tolist())
    is_tv = df["split"] == "trainval"
    df.loc[is_tv & df["patient"].isin(val_patients), "split"] = "val"
    df.loc[is_tv & ~df["patient"].isin(val_patients), "split"] = "train"
    df = df[df["split"] != "none"].reset_index(drop=True)
    assert_no_patient_leak(df)
    return df


def assert_no_patient_leak(df: pd.DataFrame) -> None:
    sets = {s: set(df.loc[df["split"] == s, "patient"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = sets[a] & sets[b]
        assert not inter, f"FUITE : {len(inter)} patients communs entre {a} et {b}"


def curated_normals(df: pd.DataFrame, split: str = "train") -> pd.Series:
    """Normaux « propres » : images No Finding de patients dont TOUTES les images sont No Finding."""
    sub = df[df["split"] == split]
    all_normal = sub.groupby("patient")["normal"].min()
    good = set(all_normal[all_normal == 1].index)
    return (df["split"] == split) & (df["normal"] == 1) & df["patient"].isin(good)


# ----------------------------------------------------------------------------- cache
def _load_resize(args):
    path, size = args
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("L").resize((size, size), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)


def build_cache(paths: list[str], out_path: str | Path, size: int = 256, workers: int = 4, log_every: int = 5000) -> Path:
    """Toutes les images redimensionnées une seule fois dans un memmap uint8 (N, size, size)."""
    out_path = Path(out_path)
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(len(paths), size, size))
    with Pool(workers) as pool:
        for i, arr in enumerate(pool.imap(_load_resize, [(p, size) for p in paths], chunksize=64)):
            mm[i] = arr
            if log_every and (i + 1) % log_every == 0:
                print(f"  cache {i + 1}/{len(paths)}", flush=True)
    mm.flush()
    del mm
    return out_path


# ----------------------------------------------------------------------------- Dataset
def make_transforms(img_size: int, train: bool):
    import torch
    from torchvision.transforms import v2 as T
    ops = []
    if train:
        ops += [
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            T.RandomAffine(degrees=7, translate=(0.05, 0.05)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]  # pas de flip horizontal : le cœur doit rester à gauche du patient
    else:
        ops += [T.Resize((img_size, img_size), antialias=True)]
    ops += [T.ToDtype(torch.float32, scale=True)]
    return T.Compose(ops)


class CXRDataset:
    """Lit le cache memmap. Renvoie (image 3xHxW normalisée, labels 14) ou l'image seule."""

    def __init__(self, cache_path, rows: np.ndarray, labels: np.ndarray | None, img_size: int, train: bool):
        import torch
        self.cache_path, self.rows, self.labels = str(cache_path), np.asarray(rows), labels
        self.tf = make_transforms(img_size, train)
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        self._mm = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        if self._mm is None:
            self._mm = np.load(self.cache_path, mmap_mode="r")
        x = torch.from_numpy(np.array(self._mm[self.rows[i]]))[None]  # (1,S,S) uint8
        x = self.tf(x).expand(3, -1, -1)
        x = (x - self.mean) / self.std
        if self.labels is None:
            return x
        return x, torch.from_numpy(self.labels[i].astype(np.float32))
