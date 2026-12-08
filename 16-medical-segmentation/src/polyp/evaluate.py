"""Évaluation sur les 150 images de test, à la résolution d'origine.

Méthodes comparées (seuil de probabilité choisi sur la validation pour chacune) :
  - masque moyen : moyenne des masques d'entraînement (où se trouvent les polypes « en général ») ;
  - U-Net sans pré-entraînement ;
  - U-Net à encodeur ResNet18 pré-entraîné sur ImageNet.
Dice et IoU par image ; moyenne avec IC 95 % bootstrap ; test de Wilcoxon apparié entre méthodes.

  python -m polyp.evaluate
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from PIL import Image
from scipy.stats import wilcoxon

from .config import MODELS_DIR, REPORTS_DIR, SEED
from .data import build_cache, load_original, make_split, near_duplicates, to_tensor
from .model import build
from .train import predict_probs

METHODS = {"masque_moyen": "Masque moyen (référence)", "unet": "U-Net sans pré-entraînement",
           "resnet_unet": "U-Net + ResNet18 ImageNet"}


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    inter = np.logical_and(pred, gt).sum()
    s = pred.sum() + gt.sum()
    union = np.logical_or(pred, gt).sum()
    return (1.0 if s == 0 else 2 * inter / s), (1.0 if union == 0 else inter / union)


def upsample(prob: np.ndarray, shape) -> np.ndarray:
    return np.array(Image.fromarray(prob.astype(np.float32)).resize((shape[1], shape[0]), Image.BILINEAR))


def scores_at(probs, masks, thr) -> np.ndarray:
    return np.array([dice_iou(upsample(p, m.shape) > thr, m) for p, m in zip(probs, masks)])


def choose_threshold(probs, masks) -> float:
    grid = np.round(np.arange(0.1, 0.91, 0.05), 2)
    return float(max(grid, key=lambda t: scores_at(probs, masks, t)[:, 0].mean()))


def bootstrap_ci(v: np.ndarray, n: int = 5000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    torch.set_num_threads(4)
    split, d = make_split(), build_cache()
    val_masks = [load_original(s)[1] for s in split["val"]]
    test_masks = [load_original(s)[1] for s in split["test"]]
    Xv, Xt = to_tensor(d["X_val"]), to_tensor(d["X_test"])
    probs, latency = {}, {}
    mean_mask = d["Y_train"].astype(np.float32).mean(0)
    probs["masque_moyen"] = ([mean_mask] * len(Xv), [mean_mask] * len(Xt))
    for name in ("unet", "resnet_unet"):
        m = build(name if name != "resnet_unet" else "resnet_unet_scratch")   # poids chargés juste après
        m.load_state_dict(torch.load(MODELS_DIR / f"{name}.pt", map_location="cpu"))
        probs[name] = (predict_probs(m, Xv), predict_probs(m, Xt))
        t = []
        with torch.no_grad():
            for i in range(20):
                t0 = time.perf_counter()
                m(Xt[i:i + 1])
                t.append(time.perf_counter() - t0)
        latency[name] = round(1000 * float(np.median(t[3:])), 1)
    rep = {"n_test": len(Xt), "methodes": {}, "comparaisons": {}, "latence_ms_256px": latency}
    per_image = {}
    for name, (pv, pt) in probs.items():
        thr = choose_threshold(pv, val_masks)
        s = scores_at(pt, test_masks, thr)
        per_image[name] = s
        rep["methodes"][name] = {"libelle": METHODS[name], "seuil_valid": thr,
                                 "dice": float(s[:, 0].mean()), "dice_ic95": bootstrap_ci(s[:, 0]),
                                 "dice_mediane": float(np.median(s[:, 0])), "iou": float(s[:, 1].mean()),
                                 "iou_ic95": bootstrap_ci(s[:, 1]),
                                 "images_dice_inf_0_5": int((s[:, 0] < 0.5).sum())}
    for a, b in (("resnet_unet", "unet"), ("unet", "masque_moyen"), ("resnet_unet", "masque_moyen")):
        diff = per_image[a][:, 0] - per_image[b][:, 0]
        rep["comparaisons"][f"{a} - {b}"] = {"diff_dice": float(diff.mean()), "ic95": bootstrap_ci(diff),
                                             "p_wilcoxon": float(wilcoxon(per_image[a][:, 0], per_image[b][:, 0]).pvalue),
                                             "images_meilleures": int((diff > 0).sum())}
    # Sensibilité aux quasi-doublons test/entraînement (même examen) : scores sans ces images
    dups = near_duplicates(d["X_test"], d["X_train"])
    keep = np.setdiff1d(np.arange(len(Xt)), dups)
    rep["sans_quasi_doublons"] = {"exclues": [split["test"][i] for i in dups],
                                  **{n: float(per_image[n][keep, 0].mean()) for n in per_image}}
    # Dice selon la taille du polype (terciles de la surface relative)
    frac = np.array([m.mean() for m in test_masks])
    cuts = np.percentile(frac, [33.3, 66.7])
    bins = np.digitize(frac, cuts)
    rep["par_taille"] = {lab: {"n": int((bins == k).sum()), "surface_max_pct": round(100 * float(frac[bins == k].max()), 1),
                               **{n: float(per_image[n][bins == k, 0].mean()) for n in per_image}}
                         for k, lab in enumerate(["petits", "moyens", "grands"])}
    for n, h in ((n, MODELS_DIR / f"{n}_history.json") for n in ("unet", "resnet_unet")):
        if h.exists():
            info = json.loads(h.read_text())
            rep["methodes"][n].update(params=info["params"], minutes_entrainement=info["minutes"],
                                      meilleure_epoque=info["best_epoch"], epoques=info["epochs"])
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "evaluation.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    np.savez_compressed(REPORTS_DIR / "scores_par_image.npz", ids=np.array(split["test"]),
                        **{n: v for n, v in per_image.items()})
    from .figures import make_all
    make_all(rep, split["test"], probs, per_image)
    for n, m in rep["methodes"].items():
        print(f"{n:14} Dice {m['dice']:.3f} [{m['dice_ic95'][0]:.3f} ; {m['dice_ic95'][1]:.3f}]  IoU {m['iou']:.3f}  seuil {m['seuil_valid']}")
    print(json.dumps(rep["comparaisons"], indent=1))


if __name__ == "__main__":
    main()
