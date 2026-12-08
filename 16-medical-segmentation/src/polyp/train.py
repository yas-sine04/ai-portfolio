"""Entraînement sur CPU : perte BCE + Dice, AdamW, taux d'apprentissage en cosinus, sélection de
l'époque par le Dice de validation (jamais par le test).

  python -m polyp.train --model resnet_unet --epochs 40
  python -m polyp.train --model unet --epochs 40
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from .config import MODELS_DIR, SEED
from .data import SegDataset, build_cache
from .model import build, n_params


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


def batch_dice(logits, y, thr=0.5):
    p = (torch.sigmoid(logits) > thr).float()
    inter = (p * y).sum((1, 2, 3))
    denom = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return torch.where(denom > 0, 2 * inter / denom.clamp(min=1e-9), torch.ones_like(denom))


@torch.no_grad()
def predict_probs(model, X: torch.Tensor, batch: int = 16) -> np.ndarray:
    model.eval()
    return torch.cat([torch.sigmoid(model(X[i:i + batch])) for i in range(0, len(X), batch)])[:, 0].numpy()


def train(name: str, epochs: int = 40, batch: int = 8, lr: float = 1e-3, threads: int = 4) -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(threads)
    d = build_cache()
    tr = SegDataset(d["X_train"], d["Y_train"], augment=True)
    va = SegDataset(d["X_val"], d["Y_val"])
    loader = torch.utils.data.DataLoader(tr, batch_size=batch, shuffle=True,
                                         generator=torch.Generator().manual_seed(SEED))
    model = build(name)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1)
    hist, best, t0 = [], -1.0, time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in loader:
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            vl, vd = [], []
            for i in range(0, len(va), 16):
                x, y = va.X[i:i + 16], va.Y[i:i + 16]
                lg = model(x)
                vl.append((F.binary_cross_entropy_with_logits(lg, y) + dice_loss(lg, y)).item() * len(x))
                vd += batch_dice(lg, y).tolist()
        row = {"epoch": ep, "train_loss": float(np.mean(losses)), "val_loss": sum(vl) / len(va),
               "val_dice": float(np.mean(vd)), "minutes": round((time.perf_counter() - t0) / 60, 2)}
        hist.append(row)
        if row["val_dice"] > best:
            best = row["val_dice"]
            MODELS_DIR.mkdir(exist_ok=True)
            torch.save(model.state_dict(), MODELS_DIR / f"{name}.pt")
        print(json.dumps(row), flush=True)
    info = {"model": name, "params": n_params(model), "epochs": epochs, "batch": batch, "lr": lr,
            "best_epoch": max(hist, key=lambda r: r["val_dice"])["epoch"], "best_val_dice": best,
            "minutes": hist[-1]["minutes"], "history": hist}
    (MODELS_DIR / f"{name}_history.json").write_text(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["unet", "resnet_unet", "resnet_unet_scratch"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    info = train(a.model, a.epochs, a.batch, a.lr)
    print({k: v for k, v in info.items() if k != "history"})


if __name__ == "__main__":
    main()
