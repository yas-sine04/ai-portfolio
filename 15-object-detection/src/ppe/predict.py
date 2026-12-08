"""Inférence : image, dossier d'images ou vidéo → images/vidéo annotées + rapport de conformité JSON.

  ppe-detect chantier.jpg --poids runs/yolo11n_aug/weights/best.pt
  ppe-detect photos/ --sortie sorties/
  ppe-detect video.mp4 --sortie sorties/ --tous-les 2     # une image sur 2

Personne encadrée en vert = casque et gilet vus ; en rouge = tête nue ou absence de gilet détectée
(infraction) ; en orange = un équipement n'est pas vu, sans infraction détectée (à vérifier).
Le seuil d'infraction est celui fixé sur la validation (reports/evaluation.json), sinon --conf.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from .compliance import Box, infraction_thresholds, report_people
from .config import CLASSES, IMGSZ, NOMS_FR, PERSON, PROJECT_DIR, REPORTS_DIR

DEFAULT_WEIGHTS = PROJECT_DIR / "models" / "ppe_yolo11n.pt"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
BGR = {0: (67, 160, 46), 1: (61, 38, 215), 2: (0, 140, 240), 4: (0, 200, 230)}
STATUT_BGR = {"conforme": (67, 160, 46), "infraction": (61, 38, 215), "à vérifier": (0, 140, 240)}


def validation_thresholds() -> dict | None:
    """Seuils « détection directe » choisis sur la validation (F1 maximal au niveau image)."""
    f = REPORTS_DIR / "evaluation.json"
    if not f.exists():
        return None
    c = json.loads(f.read_text())["conformite"]
    return {k: c[k]["directe"]["seuil_valid"] for k in ("casque", "gilet")}


def detect(model, frame, conf: float) -> list[Box]:
    r = model.predict(frame, imgsz=IMGSZ, conf=min(conf, 0.2), device="cpu", verbose=False)[0]
    return [Box(int(c), float(s), *xyxy) for xyxy, c, s in
            zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]


def annotate(frame, boxes: list[Box], people: list[dict], conf: float, seuil=None):
    thr = infraction_thresholds(conf, seuil)
    for b in boxes:
        if b.cls != PERSON and b.conf >= thr.get(b.cls, conf):
            p1, p2 = (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2))
            cv2.rectangle(frame, p1, p2, BGR[b.cls], 2)
            cv2.putText(frame, f"{NOMS_FR[CLASSES[b.cls]]} {b.conf:.2f}", (p1[0], max(12, p1[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, BGR[b.cls], 1, cv2.LINE_AA)
    for p in people:
        x1, y1, x2, y2 = p["boite"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), STATUT_BGR[p["statut"]], 2)
    return frame


def bilan(people: list[dict]) -> dict:
    return {"infractions": sum(p["statut"] == "infraction" for p in people),
            "a_verifier": sum(p["statut"] == "à vérifier" for p in people)}


def run_image(model, path: Path, out_dir: Path, conf: float, seuil: float | None = None) -> dict:
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit(f"image illisible : {path}")
    t0 = time.perf_counter()
    boxes = detect(model, frame, conf)
    people = report_people(boxes, conf, seuil)
    ms = 1000 * (time.perf_counter() - t0)
    cv2.imwrite(str(out_dir / f"{path.stem}_annote.jpg"), annotate(frame, boxes, people, conf, seuil))
    return {"fichier": path.name, "personnes": people, **bilan(people), "latence_ms": round(ms, 1)}


def run_video(model, path: Path, out_dir: Path, conf: float, every: int = 1, seuil: float | None = None) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"vidéo illisible : {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_annote.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (w, h))
    frames, t0, i = [], time.perf_counter(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            boxes = detect(model, frame, conf)
            people = report_people(boxes, conf, seuil)
            writer.write(annotate(frame, boxes, people, conf, seuil))
            frames.append({"image": i, "temps_s": round(i / fps, 2), "personnes": len(people), **bilan(people)})
        i += 1
    cap.release()
    writer.release()
    dt = time.perf_counter() - t0
    return {"fichier": path.name, "images_lues": i, "images_analysees": len(frames),
            "images_par_seconde": round(len(frames) / dt, 2) if dt else None,
            "images_avec_infraction": sum(f["infractions"] > 0 for f in frames),
            "images_a_verifier": sum(f["a_verifier"] > 0 and not f["infractions"] for f in frames), "detail": frames}


def main(argv=None):
    from ultralytics import YOLO
    ap = argparse.ArgumentParser(description="Détection d'EPI et contrôle de conformité")
    ap.add_argument("source", type=Path)
    ap.add_argument("--poids", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--sortie", type=Path, default=Path("sorties"))
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--tous-les", type=int, default=1, help="vidéo : analyser une image sur N")
    ap.add_argument("--seuil-infraction", type=float, default=None,
                    help="par défaut : seuil fixé sur la validation (reports/evaluation.json), sinon --conf")
    a = ap.parse_args(argv)
    a.sortie.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(a.poids))
    seuil = a.seuil_infraction if a.seuil_infraction is not None else validation_thresholds()
    src = a.source
    if src.is_dir():
        results = [run_image(model, p, a.sortie, a.conf, seuil) for p in sorted(src.iterdir())
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    elif src.suffix.lower() in VIDEO_EXT:
        results = [run_video(model, src, a.sortie, a.conf, a.tous_les, seuil)]
    else:
        results = [run_image(model, src, a.sortie, a.conf, seuil)]
    (a.sortie / "rapport.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for r in results:
        summary = {k: v for k, v in r.items() if k not in ("personnes", "detail")}
        print(json.dumps(summary, ensure_ascii=False))
    return results


if __name__ == "__main__":
    main()
