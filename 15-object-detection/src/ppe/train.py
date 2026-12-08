"""Fine-tuning de YOLO11 (pré-entraîné sur COCO) sur CPU.

  python -m ppe.train --name yolo11n_aug --epochs 30
  python -m ppe.train --name yolo11n_sans_aug --epochs 30 --sans-augmentation

L'augmentation par défaut d'Ultralytics (mosaïque, couleurs HSV, retournement, échelle, translation,
effacement aléatoire) est comparée à un entraînement sans aucune augmentation, toutes choses égales.
Le choix du meilleur modèle se fait sur la validation (119 images) ; le test (90 images) ne sert qu'au
rapport final.
"""
from __future__ import annotations

import argparse
import json
import time

from .config import IMGSZ, MODELS_CACHE, RUNS_DIR, SEED
from .data import write_yaml

NO_AUG = dict(mosaic=0.0, mixup=0.0, copy_paste=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, fliplr=0.0, flipud=0.0,
              degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0, erasing=0.0, auto_augment=None,
              close_mosaic=0)


def train(name: str, model: str = "yolo11n.pt", epochs: int = 30, imgsz: int = IMGSZ, batch: int = 16,
          augment: bool = True, workers: int = 4) -> dict:
    from ultralytics import YOLO
    data = write_yaml()
    yolo = YOLO(str(MODELS_CACHE / model))
    t0 = time.perf_counter()
    yolo.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device="cpu", workers=workers,
               seed=SEED, deterministic=True, project=str(RUNS_DIR), name=name, exist_ok=True,
               patience=100, plots=True, verbose=False, **({} if augment else NO_AUG))
    info = {"name": name, "model": model, "epochs": epochs, "imgsz": imgsz, "batch": batch,
            "augmentation": augment, "duree_min": round((time.perf_counter() - t0) / 60, 1)}
    (RUNS_DIR / name / "entrainement.json").write_text(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--sans-augmentation", action="store_true")
    a = ap.parse_args()
    print(train(a.name, a.model, a.epochs, a.imgsz, a.batch, augment=not a.sans_augmentation))


if __name__ == "__main__":
    main()
