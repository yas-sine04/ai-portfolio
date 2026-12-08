"""Figures du rapport (toutes à partir de reports/evaluation.json et des sorties d'entraînement)."""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from .compliance import infraction_thresholds, report_people  # noqa: E402
from .config import CLASSES, FIGURES_DIR, NOMS_FR, PERSON, RUNS_DIR  # noqa: E402

BLUE, GREY = "#2a6f97", "#b0b7bf"
STATUT_RGB = {"conforme": (46, 160, 67), "infraction": (215, 38, 61), "à vérifier": (240, 140, 0)}
COLORS = {0: (46, 160, 67), 1: (215, 38, 61), 2: (240, 140, 0), 3: (42, 111, 151), 4: (230, 200, 0)}


def ap_by_class(rep, path):
    d = rep["detection"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = CLASSES
    vals = [100 * d["ap50_recalculee"][n] for n in names]
    lo = [100 * d["ap50_recalculee"][n] - 100 * d["ic95"][n][0] for n in names]
    hi = [100 * d["ic95"][n][1] - 100 * d["ap50_recalculee"][n] for n in names]
    x = range(len(names))
    ax.bar(x, vals, 0.55, yerr=[lo, hi], capsize=3, color=BLUE, label="YOLO11n fine-tuné", error_kw={"elinewidth": 1})
    ref = rep["reference_coco_personne"]
    ax.bar(PERSON + 0.33, 100 * ref["ap50"], 0.22, color=GREY, label="YOLO11n COCO sans entraînement (personne)",
           yerr=[[100 * (ref["ap50"] - ref["ic95"][0])], [100 * (ref["ic95"][1] - ref["ap50"])]], capsize=3)
    for i, v in enumerate(vals):
        ax.text(i, 2, f"{v:.0f}", ha="center", color="white", fontsize=9)
    ax.set_xticks(list(x), [NOMS_FR[n] for n in names])
    ax.set_ylabel("AP50 sur le test (%)")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Détection par classe, 90 images de test (IC 95 % bootstrap)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compliance_bars(rep, path):
    c = rep["conformite"]
    labels = {"directe": "Détection directe\n(tête nue / sans gilet)", "regle": "Règle\n(personne sans casque/gilet)",
              "union": "Union des deux"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, kind, title in zip(axes, ("casque", "gilet"), ("Infraction casque", "Infraction gilet")):
        ms = ["directe", "regle", "union"]
        f1 = [100 * c[kind][m]["f1"] for m in ms]
        err = [[100 * c[kind][m]["f1"] - 100 * c[kind][m]["f1_ic95"][0] for m in ms],
               [100 * c[kind][m]["f1_ic95"][1] - 100 * c[kind][m]["f1"] for m in ms]]
        ax.bar(range(3), f1, 0.55, yerr=err, capsize=3, color=[GREY, BLUE, "#61a5c2"], error_kw={"elinewidth": 1})
        for i, m in enumerate(ms):
            ax.text(i, 2, f"P {100 * c[kind][m]['precision']:.0f}\nR {100 * c[kind][m]['rappel']:.0f}", ha="center",
                    fontsize=7.5, color="white" if m != "directe" else "#222")
        ax.set_xticks(range(3), [labels[m] for m in ms], fontsize=7.5)
        ax.set_title(f"{title} ({c[kind]['images_en_infraction_test']}/{c[kind]['images_test']} images)", fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("F1 au niveau image (%)")
    axes[0].set_ylim(0, 105)
    fig.suptitle("Repérer les images en infraction (seuil fixé sur la validation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def training_curves(path, runs=("yolo11n_aug", "yolo11n_sans_aug")):
    labels = {"yolo11n_aug": "avec augmentation", "yolo11n_sans_aug": "sans augmentation"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    found = False
    for name, color in zip(runs, (BLUE, GREY)):
        f = RUNS_DIR / name / "results.csv"
        if not f.exists():
            continue
        found = True
        rows = list(csv.DictReader(open(f)))
        ep = [int(float(r["epoch"])) for r in rows]
        axes[0].plot(ep, [100 * float(r["metrics/mAP50(B)"]) for r in rows], color=color, label=labels.get(name, name))
        axes[1].plot(ep, [float(r["train/box_loss"]) for r in rows], color=color, ls="-", label=f"{labels.get(name, name)} : train")
        axes[1].plot(ep, [float(r["val/box_loss"]) for r in rows], color=color, ls="--", label=f"{labels.get(name, name)} : validation")
    if not found:
        plt.close(fig)
        return
    axes[0].set_ylabel("mAP50 validation (%)")
    axes[1].set_ylabel("Perte de boîte")
    for ax in axes:
        ax.set_xlabel("Époque")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def examples(model, imgs, gts, preds, path, n=6, conf=0.4, seuil=None):
    """Prédictions sur des images de test : celles qui contiennent une infraction d'abord."""
    order = sorted(range(len(imgs)), key=lambda i: (not any(b.cls in (1, 2) for b in gts[i]), i))[:n]
    tiles = []
    font = ImageFont.load_default(size=22)
    thr = infraction_thresholds(conf, seuil)
    for i in order:
        im = Image.open(imgs[i]).convert("RGB")
        d = ImageDraw.Draw(im)
        for b in preds[i]:
            if b.conf >= thr.get(b.cls, conf) and b.cls != PERSON:
                d.rectangle([b.x1, b.y1, b.x2, b.y2], outline=COLORS[b.cls], width=4)
                label = f"{NOMS_FR[CLASSES[b.cls]]} {b.conf:.2f}"
                x, y = b.x1, max(0, b.y1 - 26)
                d.rectangle(d.textbbox((x, y), label, font=font), fill=COLORS[b.cls])
                d.text((x, y), label, fill="white", font=font)
        for p in report_people(preds[i], conf, seuil):
            x1, y1, x2, y2 = p["boite"]
            d.rectangle([x1, y1, x2, y2], outline=STATUT_RGB[p["statut"]], width=3)
        tiles.append(im.resize((420, 420)))
    W = Image.new("RGB", (3 * 420, 2 * 420), "white")
    for k, t in enumerate(tiles):
        W.paste(t, ((k % 3) * 420, (k // 3) * 420))
    W.save(path, quality=90)


def make_all(rep, model, imgs, gts, preds):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ap_by_class(rep, FIGURES_DIR / "ap_par_classe.png")
    compliance_bars(rep, FIGURES_DIR / "conformite_images.png")
    training_curves(FIGURES_DIR / "courbes_entrainement.png")
    seuil = {k: rep["conformite"][k]["directe"]["seuil_valid"] for k in ("casque", "gilet")}
    examples(model, imgs, gts, preds, FIGURES_DIR / "exemples_test.jpg", seuil=seuil)
