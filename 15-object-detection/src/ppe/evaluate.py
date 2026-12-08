"""Évaluation sur le test (90 images, jamais utilisé pour un choix) :

1. détection : AP50 et AP50-95 par classe (Ultralytics) + AP50 recalculée avec IC 95 % bootstrap ;
2. référence sans entraînement : YOLO11n COCO, seule la classe « personne » est comparable ;
3. conformité au niveau image (« l'image contient-elle une infraction casque / gilet ? ») : méthodes
   directe, règle et union ; seuil choisi sur la validation (F1 maximal), appliqué au test ;
4. latence d'inférence sur CPU.

  python -m ppe.evaluate --weights runs/yolo11n_aug/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from .compliance import Box, image_scores, image_truth
from .config import CLASSES, COCO_PERSON, IMGSZ, MODELS_CACHE, PERSON, REPORTS_DIR, RUNS_DIR
from .data import images, load_gt, write_yaml
from .metrics import APEvaluator, ap_from_matches, paired_bootstrap


def predict_boxes(model, paths: list[Path], conf: float = 0.001, classes=None, remap=None) -> tuple[list[list[Box]], list[float]]:
    out, times = [], []
    for p in paths:
        t0 = time.perf_counter()
        r = model.predict(str(p), imgsz=IMGSZ, conf=conf, iou=0.7, device="cpu", verbose=False, classes=classes,
                          max_det=300)[0]
        times.append(time.perf_counter() - t0)
        bx = []
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            c = int(c)
            bx.append(Box(remap.get(c, -1) if remap else c, float(s), x1, y1, x2, y2))
        out.append(bx)
    return out, times


def ultralytics_val(weights: str, split: str = "test") -> dict:
    from ultralytics import YOLO
    m = YOLO(weights).val(data=str(write_yaml()), split=split, imgsz=IMGSZ, batch=8, device="cpu", conf=0.001,
                          iou=0.7, plots=True, project=str(RUNS_DIR), name=f"val_{split}_{Path(weights).parts[-3]}",
                          exist_ok=True, verbose=False)
    b = m.box
    return {"map50": float(b.map50), "map50_95": float(b.map),
            "par_classe": {CLASSES[int(c)]: {"ap50": float(b.ap50[i]), "ap50_95": float(b.ap[i]),
                                              "precision": float(b.p[i]), "rappel": float(b.r[i])}
                           for i, c in enumerate(b.ap_class_index)}}


def best_threshold(scores: np.ndarray, truth: np.ndarray) -> float:
    best, thr = -1.0, 0.5
    for t in np.unique(scores):
        pred = scores >= t
        tp = (pred & truth).sum()
        f1 = 2 * tp / max(pred.sum() + truth.sum(), 1)
        if f1 > best:
            best, thr = f1, float(t)
    return thr


def prf(pred: np.ndarray, truth: np.ndarray) -> dict:
    tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"precision": float(p), "rappel": float(r), "f1": float(2 * p * r / max(p + r, 1e-9)),
            "vp": int(tp), "fp": int(fp), "fn": int(fn)}


def image_ap(scores: np.ndarray, truth: np.ndarray) -> float:
    return ap_from_matches(list(zip(scores.tolist(), truth.astype(int).tolist())), int(truth.sum()))


def compliance(val_preds, val_gts, test_preds, test_gts, n_boot: int = 2000, seed: int = 0) -> dict:
    out = {}
    rng = np.random.default_rng(seed)
    for kind in ("casque", "gilet"):
        tv = np.array([image_truth(g)[kind] for g in val_gts])
        tt = np.array([image_truth(g)[kind] for g in test_gts])
        out[kind] = {"images_en_infraction_test": int(tt.sum()), "images_test": len(tt)}
        for method in ("directe", "regle", "union"):
            key = f"{kind}_{method}"
            sv = np.array([image_scores(p)[key] for p in val_preds])
            st = np.array([image_scores(p)[key] for p in test_preds])
            thr = best_threshold(sv, tv)
            pred = st >= thr
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(tt), len(tt))
                boots.append(prf(pred[i], tt[i])["f1"])
            out[kind][method] = {"seuil_valid": round(thr, 4), "ap_image": image_ap(st, tt), **prf(pred, tt),
                                 "f1_ic95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    return out


def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="autres poids (ablation), détection seulement")
    a = ap.parse_args()
    test_imgs, val_imgs = images("test"), images("val")
    test_gts, val_gts = [load_gt(p) for p in test_imgs], [load_gt(p) for p in val_imgs]
    rep = {"poids": a.weights, "images_test": len(test_imgs)}

    model = YOLO(a.weights)
    test_preds, times = predict_boxes(model, test_imgs)
    val_preds, _ = predict_boxes(model, val_imgs)
    ev = APEvaluator(test_preds, test_gts, list(range(len(CLASSES))))
    ours = ev.ap()
    boot = ev.bootstrap()
    rep["detection"] = {"ultralytics": ultralytics_val(a.weights),
                        "ap50_recalculee": {CLASSES[c]: ours[c] for c in ours},
                        "map50_recalculee": float(np.nanmean(list(ours.values()))),
                        "ic95": {"map50": boot["moyenne"], **{CLASSES[c]: v for c, v in boot["par_classe"].items()}}}
    for w in a.compare:
        rep.setdefault("ablation", {})[w] = ultralytics_val(w)
        p, _ = predict_boxes(YOLO(w), test_imgs)
        e = APEvaluator(p, test_gts, list(range(len(CLASSES))))
        rep["ablation"][w]["map50_ic95"] = e.bootstrap()["moyenne"]
        rep["ablation"][w]["difference_map50_vs_retenu"] = paired_bootstrap(ev, e)

    # Référence sans entraînement : COCO (classe 0 = personne) remappé sur notre classe « person »
    coco = YOLO(str(MODELS_CACHE / "yolo11n.pt"))
    coco_preds, _ = predict_boxes(coco, test_imgs, classes=[COCO_PERSON], remap={COCO_PERSON: PERSON})
    ce = APEvaluator(coco_preds, test_gts, [PERSON])
    rep["reference_coco_personne"] = {"ap50": ce.ap()[PERSON], "ic95": ce.bootstrap()["par_classe"][PERSON],
                                      "finetune_ap50": ours[PERSON], "finetune_ic95": boot["par_classe"][PERSON],
                                      "difference_appariee": paired_bootstrap(ev, ce, cls=PERSON)}

    rep["conformite"] = compliance(val_preds, val_gts, test_preds, test_gts)
    rep["latence_ms"] = {"mediane": round(1000 * statistics.median(times[3:]), 1),
                         "p90": round(1000 * sorted(times[3:])[int(0.9 * (len(times) - 4))], 1)}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "evaluation.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    from .figures import make_all
    make_all(rep, model, test_imgs, test_gts, test_preds)
    print(json.dumps({k: rep[k] for k in ("reference_coco_personne", "conformite", "latence_ms")}, ensure_ascii=False, indent=1))
    print("mAP50 (Ultralytics) :", rep["detection"]["ultralytics"]["map50"], "| recalculée :", rep["detection"]["map50_recalculee"])


if __name__ == "__main__":
    main()
