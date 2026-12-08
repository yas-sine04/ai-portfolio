"""Audit des annotations : personnes sans aucune annotation de tête (casque / tête nue) ou de torse
(gilet / sans gilet), et planche de 12 cas tirés au hasard pour une vérification visuelle.

  python -m ppe.audit
"""
from __future__ import annotations

import random

from PIL import Image, ImageDraw

from .compliance import _inside, head_region, torso_region
from .config import FIGURES_DIR, HELMET, NO_HELMET, NO_VEST, PERSON, VEST
from .data import images, load_gt


def missing(split: str):
    heads, n, torsos = [], 0, 0
    for img in images(split):
        gt = load_gt(img)
        for p in (b for b in gt if b.cls == PERSON):
            n += 1
            if not any(b.cls in (HELMET, NO_HELMET) and _inside(b.center, head_region(p)) for b in gt):
                heads.append((img, p, gt))
            if not any(b.cls in (VEST, NO_VEST) and _inside(b.center, torso_region(p)) for b in gt):
                torsos += 1
    return n, heads, torsos


def contact_sheet(cases, path, k: int = 12, seed: int = 3):
    random.seed(seed)
    W = Image.new("RGB", (4 * 300, 3 * 300), "white")
    for i, (img, p, gt) in enumerate(random.sample(cases, k)):
        im = Image.open(img).convert("RGB")
        d = ImageDraw.Draw(im)
        for b in gt:
            if b.cls in (HELMET, NO_HELMET):
                d.rectangle([b.x1, b.y1, b.x2, b.y2], outline="lime" if b.cls == HELMET else "red", width=2)
        d.rectangle([p.x1, p.y1, p.x2, p.y2], outline="magenta", width=4)
        d.rectangle(head_region(p), outline="white", width=1)
        pad = 40
        crop = im.crop((max(0, p.x1 - pad), max(0, p.y1 - pad), min(640, p.x2 + pad), min(640, p.y2 + pad)))
        crop.thumbnail((300, 300))
        W.paste(crop, ((i % 4) * 300, (i // 4) * 300))
    W.save(path)


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        n, heads, torsos = missing(split)
        print(f"{split}: {n} personnes, {len(heads)} sans annotation de tête, {torsos} sans annotation de torse")
        if split == "train":
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            contact_sheet(heads, FIGURES_DIR / "lacunes_annotation.jpg")
