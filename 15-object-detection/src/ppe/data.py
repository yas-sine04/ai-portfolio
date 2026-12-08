"""Jeu « construction-safety » (Roboflow 100, CC BY 4.0) : 997 / 119 / 90 images (train / valid / test
officiels), étiquettes YOLO. Écrit le fichier data.yaml d'Ultralytics avec des chemins absolus."""
from __future__ import annotations

from pathlib import Path

from .compliance import Box
from .config import CLASSES, DATA_YAML, IMGSZ, RAW_DIR

SPLITS = {"train": "train", "val": "valid", "test": "test"}


def write_yaml() -> Path:
    DATA_YAML.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"path: {RAW_DIR}"] + [f"{k}: {v}/images" for k, v in SPLITS.items()]
    lines += ["names:"] + [f"  {i}: {n}" for i, n in enumerate(CLASSES)]
    DATA_YAML.write_text("\n".join(lines) + "\n")
    return DATA_YAML


def images(split: str) -> list[Path]:
    return sorted((RAW_DIR / SPLITS.get(split, split) / "images").glob("*.jpg"))


def label_path(img: Path) -> Path:
    return img.parent.parent / "labels" / (img.stem + ".txt")


def load_gt(img: Path, size: int = IMGSZ) -> list[Box]:
    out = []
    p = label_path(img)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()[:5]
        x, y, w, h = (float(v) * size for v in (x, y, w, h))
        out.append(Box(int(c), 1.0, x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return out


if __name__ == "__main__":
    print(write_yaml().read_text())
