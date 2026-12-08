"""Kvasir-SEG : 1 000 images de coloscopie (tailles variables) et leurs masques de polypes.

- découpage aléatoire figé (graine 0) : 700 entraînement / 150 validation / 150 test, enregistré dans
  data/split.json (versionné) ;
- les images sont redimensionnées une fois en 256 × 256 et mises en cache (npz) ; l'évaluation finale
  se fait, elle, à la résolution d'origine (la prédiction est remise à la taille du masque d'origine) ;
- masques JPEG binarisés au seuil 127 (la compression laisse des bords flous).
"""
from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image

from .config import CACHE, N_TEST, N_VAL, RAW_DIR, SEED, SIZE, SPLIT_FILE

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # normalisation ImageNet (encodeur pré-entraîné)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def make_split() -> dict:
    if SPLIT_FILE.exists():
        return json.loads(SPLIT_FILE.read_text())
    ids = sorted(p.stem for p in (RAW_DIR / "images").glob("*.jpg"))
    rng = np.random.default_rng(SEED)
    rng.shuffle(ids)
    split = {"test": sorted(ids[:N_TEST]), "val": sorted(ids[N_TEST:N_TEST + N_VAL]), "train": sorted(ids[N_TEST + N_VAL:])}
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(split, indent=0))
    return split


def load_original(stem: str) -> tuple[np.ndarray, np.ndarray]:
    img = np.array(Image.open(RAW_DIR / "images" / f"{stem}.jpg").convert("RGB"))
    mask = np.array(Image.open(RAW_DIR / "masks" / f"{stem}.jpg").convert("L")) > 127
    return img, mask


def build_cache() -> dict:
    if CACHE.exists():
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}
    split = make_split()
    out = {}
    for name, ids in split.items():
        X = np.zeros((len(ids), SIZE, SIZE, 3), np.uint8)
        Y = np.zeros((len(ids), SIZE, SIZE), np.uint8)
        for i, s in enumerate(ids):
            img, mask = load_original(s)
            X[i] = np.array(Image.fromarray(img).resize((SIZE, SIZE), Image.BILINEAR))
            Y[i] = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.NEAREST)) > 127
        out[f"X_{name}"], out[f"Y_{name}"] = X, Y
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out


def to_tensor(X: np.ndarray) -> torch.Tensor:
    x = (X.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


class SegDataset(torch.utils.data.Dataset):
    """Augmentations simples et sûres pour l'endoscopie : retournements, rotations de 90°, luminosité et
    contraste légers. Pas de déformation de couleur forte (la couleur est informative)."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, augment: bool = False, seed: int = SEED):
        self.X, self.Y, self.augment = to_tensor(X), torch.from_numpy(Y.astype(np.float32))[:, None], augment
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, y = self.X[i], self.Y[i]
        if self.augment:
            r = torch.rand(4, generator=self.g)
            if r[0] < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if r[1] < 0.5:
                x, y = x.flip(-2), y.flip(-2)
            k = int(r[2] * 4)
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
            a = 1 + (torch.rand(1, generator=self.g) - 0.5) * 0.3      # contraste ±15 %
            b = (torch.rand(1, generator=self.g) - 0.5) * 0.3          # luminosité
            x = x * a + b
        return x, y


def dhash(X: np.ndarray) -> np.ndarray:
    """Empreinte perceptuelle (dHash 16 × 16 = 256 bits) pour repérer les quasi-doublons."""
    out = []
    for x in X:
        g = np.array(Image.fromarray(x).convert("L").resize((17, 16)), dtype=np.float32)
        out.append((g[:, 1:] > g[:, :-1]).ravel())
    return np.array(out)


def near_duplicates(X_test: np.ndarray, X_train: np.ndarray, max_bits: int = 35) -> list[int]:
    """Indices des images de test dont une image d'entraînement est un quasi-doublon (même examen,
    quelques secondes d'écart). Seuil vérifié à l'œil : 1 et 33 bits = doublons, 37 et 43 = non."""
    a, b = dhash(X_test), dhash(X_train)
    dist = (a[:, None, :] != b[None, :, :]).sum(-1).min(1)
    return [int(i) for i in np.where(dist <= max_bits)[0]]
