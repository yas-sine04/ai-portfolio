"""Figures : exemples (meilleur, médian, pire), distribution des Dice, courbes d'apprentissage, taille."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import FIGURES_DIR, MODELS_DIR  # noqa: E402
from .data import load_original  # noqa: E402
from .evaluate import METHODS, upsample  # noqa: E402

COL = {"masque_moyen": "#b0b7bf", "unet": "#61a5c2", "resnet_unet": "#2a6f97"}


def overlay(img, gt, pred):
    out = img.astype(np.float32) / 255
    out[gt & ~pred] = 0.4 * out[gt & ~pred] + 0.6 * np.array([1.0, 0.85, 0.0])   # manqué : jaune
    out[pred & ~gt] = 0.4 * out[pred & ~gt] + 0.6 * np.array([0.9, 0.1, 0.2])    # en trop : rouge
    out[pred & gt] = 0.5 * out[pred & gt] + 0.5 * np.array([0.1, 0.8, 0.3])      # juste : vert
    return out


def examples(ids, probs, per_image, rep, path, model="resnet_unet"):
    s = per_image[model][:, 0]
    order = np.argsort(s)
    picks = [("Meilleur", order[-1]), ("Bon", order[int(0.75 * len(s))]), ("Médian", order[len(s) // 2]),
             ("Difficile", order[int(0.1 * len(s))]), ("Pire", order[0])]
    thr = rep["methodes"][model]["seuil_valid"]
    fig, axes = plt.subplots(2, len(picks), figsize=(3.1 * len(picks), 6.4))
    for j, (lab, i) in enumerate(picks):
        img, gt = load_original(ids[i])
        pred = upsample(probs[model][1][i], gt.shape) > thr
        axes[0, j].imshow(img)
        axes[0, j].set_title(f"{lab} : Dice {s[i]:.2f}", fontsize=9)
        axes[1, j].imshow(overlay(img, gt, pred))
        for ax in axes[:, j]:
            ax.axis("off")
    fig.text(0.5, 0.01, "Vert : polype trouvé · jaune : partie manquée · rouge : fausse détection",
             ha="center", fontsize=9)
    fig.suptitle(f"{METHODS[model]} sur le test (exemples classés par Dice)", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def distribution(per_image, rep, path):
    names = list(per_image)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    parts = ax.violinplot([per_image[n][:, 0] for n in names], showmedians=True, widths=0.8)
    for b, n in zip(parts["bodies"], names):
        b.set_facecolor(COL[n])
        b.set_alpha(0.8)
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[k].set_color("#333")
        parts[k].set_linewidth(1)
    for i, n in enumerate(names, 1):
        m = rep["methodes"][n]
        ax.text(i, 1.06, f"moyenne {m['dice']:.2f}\n[{m['dice_ic95'][0]:.2f} ; {m['dice_ic95'][1]:.2f}]",
                ha="center", fontsize=8)
    ax.set_xticks(range(1, len(names) + 1), [METHODS[n] for n in names], fontsize=8.5)
    ax.set_ylabel("Dice par image (test)")
    ax.set_ylim(0, 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def curves(path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for n in ("unet", "resnet_unet"):
        f = MODELS_DIR / f"{n}_history.json"
        if not f.exists():
            continue
        h = json.loads(f.read_text())["history"]
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], color=COL[n], label=f"{METHODS[n]} : train")
        axes[0].plot(ep, [r["val_loss"] for r in h], color=COL[n], ls="--", label=f"{METHODS[n]} : validation")
        axes[1].plot(ep, [r["val_dice"] for r in h], color=COL[n], label=METHODS[n])
    axes[0].set_ylabel("Perte BCE + Dice")
    axes[1].set_ylabel("Dice de validation (256 px)")
    for ax in axes:
        ax.set_xlabel("Époque")
        ax.legend(frameon=False, fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def by_size(rep, path):
    labs = list(rep["par_taille"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    w = 0.26
    for j, n in enumerate(METHODS):
        ax.bar([i + (j - 1) * w for i in range(3)], [rep["par_taille"][l][n] for l in labs], w, color=COL[n], label=METHODS[n])
    ax.set_xticks(range(3), [f"{l}\n(n={rep['par_taille'][l]['n']}, ≤ {rep['par_taille'][l]['surface_max_pct']} % de l'image)"
                             for l in labs], fontsize=8)
    ax.set_ylabel("Dice moyen (test)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_all(rep, ids, probs, per_image):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    examples(ids, probs, per_image, rep, FIGURES_DIR / "exemples_test.png")
    distribution(per_image, rep, FIGURES_DIR / "dice_par_image.png")
    curves(FIGURES_DIR / "courbes_apprentissage.png")
    by_size(rep, FIGURES_DIR / "dice_par_taille.png")
