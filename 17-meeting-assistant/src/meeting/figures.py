"""Figures du README, à partir des rapports JSON (aucun calcul lourd).

python -m meeting.figures
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import ami, diarization as D  # noqa: E402
from .config import FIGURES_DIR, REPORTS_DIR  # noqa: E402

BLUE, GREY, LIGHT, ORANGE = "#2a6f97", "#8d99a6", "#c9d1d9", "#d17a22"


def _load(name):
    p = REPORTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def asr_models(sel: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m, r in sel["results"].items():
        lo, hi = r["wer_ci95"]
        c = BLUE if m == sel["chosen"] else GREY
        ax.errorbar(r["rtf"], 100 * r["wer"], yerr=[[100 * (r["wer"] - lo)], [100 * (hi - r["wer"])]],
                    fmt="o", color=c, capsize=3)
        # base et distil-small.en ont un RTF et un WER proches : étiquette de base à gauche du point
        left = m == "base"
        ax.annotate(m + (" (retenu)" if m == sel["chosen"] else ""), (r["rtf"], 100 * r["wer"]),
                    textcoords="offset points", xytext=(-7 if left else 7, 4 if not left else 2), fontsize=8.5,
                    color=c, ha="right" if left else "left")
    ax.axvline(0.5, color=LIGHT, ls="--", lw=1)
    ax.text(0.5, ax.get_ylim()[1], " limite RTF 0,5", fontsize=8, color=GREY, va="top")
    ax.set_xlabel("Facteur temps réel sur 4 cœurs (calcul / durée audio)")
    ax.set_ylabel("WER (%)")
    ax.set_title(f"Choix du modèle Whisper : extraits de 10 min de {len(sel['meetings'])} réunions de dev",
                 fontsize=9.5)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "asr_modeles_dev.png", dpi=150)
    plt.close(fig)


def der(test: dict) -> None:
    names = {"une_personne": "Une seule personne\n(référence naïve)", "seuil_dev": "Seuil réglé sur le dev\n(nb de locuteurs estimé)",
             "oracle_k": "Vrai nombre de\nlocuteurs (oracle)"}
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = [0.0] * 3
    keys = list(names)
    for comp, color, label in (("missed", LIGHT, "Parole manquée"), ("false_alarm", GREY, "Fausse alarme"),
                               ("confusion", BLUE, "Confusion de locuteur")):
        vals = [100 * test["methods"][k][comp] for k in keys]
        ax.bar(range(3), vals, 0.55, bottom=bottom, color=color, label=label)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, k in enumerate(keys):
        lo, hi = test["methods"][k]["der_ci95"]
        ax.text(i, bottom[i] + 1, f"{bottom[i]:.1f} %\n[{100 * lo:.1f} ; {100 * hi:.1f}]", ha="center", fontsize=8.5)
    ax.set_xticks(range(3), [names[k] for k in keys], fontsize=8.5)
    ax.set_ylabel("DER (%), tolérance 0,25 s")
    ax.set_ylim(0, max(bottom) * 1.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title(f"Diarisation sur les {len(test['meetings'])} réunions de test AMI", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "der_test.png", dpi=150)
    plt.close(fig)


def rouge(res: dict) -> None:
    names = {"llm_reference": "LLM, transcription\nmanuelle", "llm_pipeline": "LLM, chaîne\ncomplète",
             "llm_troncature": "LLM, début seul\n(troncature)", "textrank": "TextRank\n(extractif)",
             "lead": "Début de la\nréunion (lead)"}
    systems = [s for s in names if s in res["systems"]]
    fig, ax = plt.subplots(figsize=(8.4, 4))
    width = 0.27
    for j, (mt, color) in enumerate((("rouge1", BLUE), ("rouge2", ORANGE), ("rougeL", GREY))):
        for i, s in enumerate(systems):
            a = res["systems"][s][mt]
            lo, hi = a["ci95"]
            x = i + (j - 1) * width
            ax.bar(x, 100 * a["mean"], width, color=color, label=mt.upper().replace("ROUGEL", "ROUGE-L")
                   .replace("ROUGE1", "ROUGE-1").replace("ROUGE2", "ROUGE-2") if i == 0 else None)
            ax.errorbar(x, 100 * a["mean"], yerr=[[100 * (a["mean"] - lo)], [100 * (hi - a["mean"])]],
                        color="#333", capsize=2, lw=0.8)
    ax.set_xticks(range(len(systems)), [names[s] for s in systems], fontsize=8.5)
    ax.set_ylabel("F1 (%) face au résumé humain AMI")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    ax.set_title(f"Résumés des {len(res['meetings'])} réunions de test (IC 95 % bootstrap)", fontsize=10)
    _style(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rouge_test.png", dpi=150)
    plt.close(fig)


def timeline(test: dict, meeting: str = "IS1009a", t1: float = 300.0) -> None:
    from .eval_diar import feat_path

    ref = ami.reference_diarization(meeting)
    f = D.DiarizationFeatures.load(feat_path(meeting))
    hyp = D.diarize(feats=f, threshold=test["threshold"], min_cluster_frac=test["min_cluster_frac"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.4), sharex=True)
    palette = ["#2a6f97", "#d17a22", "#5c946e", "#a23e48", "#8d6cab", "#c9b037", "#555"]
    for ax, segs, title in ((axes[0], ref, "Référence (annotations AMI)"), (axes[1], hyp, "Diarisation automatique")):
        labels = sorted({s for *_, s in segs})
        for s, e, k in segs:
            if s < t1:
                y = labels.index(k)
                ax.broken_barh([(s, min(e, t1) - s)], (y - 0.4, 0.8), color=palette[y % len(palette)])
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        _style(ax)
    axes[1].set_xlabel("Temps (s)")
    axes[1].set_xlim(0, t1)
    fig.suptitle(f"{meeting}, 5 premières minutes (les couleurs ne se correspondent pas d'une ligne à l'autre)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "chronologie_diarisation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if sel := _load("asr_selection_dev.json"):
        asr_models(sel)
    if test := _load("diarisation_test.json"):
        der(test)
        timeline(test)
    if res := _load("resume_test.json"):
        rouge(res)


if __name__ == "__main__":
    main()
