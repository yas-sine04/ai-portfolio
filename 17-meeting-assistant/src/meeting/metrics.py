"""Métriques : WER et cpWER (transcription), DER (diarisation), ROUGE (résumé), intervalles bootstrap."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


# --------------------------------------------------------------------------- texte
@lru_cache(maxsize=1)
def _normalizer():
    # Normaliseur anglais de Whisper (port MIT) : minuscules, ponctuation, hésitations (um, uh, mm-hmm)
    # retirées, nombres et orthographe britannique/américaine unifiés. C'est la convention des bancs
    # d'essai publics (ESB, Open ASR Leaderboard) pour AMI.
    from whisper_normalizer.english import EnglishTextNormalizer
    return EnglishTextNormalizer()


def normalize(text: str) -> str:
    return " ".join(_normalizer()(text).split())


def word_errors(ref: str, hyp: str) -> dict:
    """Comptes d'erreurs après normalisation : substitutions, suppressions, insertions, mots de référence."""
    import jiwer

    r, h = normalize(ref), normalize(hyp)
    if not r:
        return {"sub": 0, "del": 0, "ins": len(h.split()), "n_ref": 0}
    if not h:
        return {"sub": 0, "del": len(r.split()), "ins": 0, "n_ref": len(r.split())}
    o = jiwer.process_words(r, h)
    return {"sub": o.substitutions, "del": o.deletions, "ins": o.insertions, "n_ref": len(r.split())}


def wer_from(counts: dict | list[dict]) -> float:
    """WER = (S + D + I) / N, cumulé sur plusieurs documents si on passe une liste (pondération par mots)."""
    cs = counts if isinstance(counts, list) else [counts]
    n = sum(c["n_ref"] for c in cs)
    return sum(c["sub"] + c["del"] + c["ins"] for c in cs) / n if n else float("nan")


def cp_word_errors(ref_by_spk: dict[str, str], hyp_by_spk: dict[str, str]) -> dict:
    """cpWER (concatenated minimum-permutation WER, défi CHiME-6) : textes concaténés par locuteur, puis
    meilleure correspondance locuteur de référence ↔ locuteur prédit (algorithme hongrois). Un locuteur
    sans correspondant compte entièrement en suppressions ou en insertions. Mesure à la fois la transcription
    et l'attribution : un mot juste attribué à la mauvaise personne compte comme une erreur."""
    from scipy.optimize import linear_sum_assignment

    refs, hyps = list(ref_by_spk), list(hyp_by_spk)
    n = max(len(refs), len(hyps))
    cost = np.zeros((n, n))
    cache: dict[tuple[int, int], dict] = {}
    for i in range(n):
        for j in range(n):
            r = ref_by_spk[refs[i]] if i < len(refs) else ""
            h = hyp_by_spk[hyps[j]] if j < len(hyps) else ""
            c = word_errors(r, h)
            cache[i, j] = c
            cost[i, j] = c["sub"] + c["del"] + c["ins"]
    rows, cols = linear_sum_assignment(cost)
    tot = {"sub": 0, "del": 0, "ins": 0, "n_ref": 0}
    for i, j in zip(rows, cols):
        for k in tot:
            tot[k] += cache[i, j][k]
    tot["mapping"] = {refs[i]: hyps[j] for i, j in zip(rows, cols) if i < len(refs) and j < len(hyps)}
    return tot


# --------------------------------------------------------------------------- diarisation
def _annotation(segments: list[tuple], uri: str = "m"):
    from pyannote.core import Annotation, Segment

    ann = Annotation(uri=uri)
    for k, (s, e, spk) in enumerate(segments):
        if e > s:
            ann[Segment(s, e), k] = spk
    return ann


def der_components(ref: list[tuple], hyp: list[tuple], collar: float = 0.25, skip_overlap: bool = False) -> dict:
    """DER et ses composantes (secondes) : parole manquée, fausse alarme, confusion de locuteur.
    collar : tolérance (s) de part et d'autre de chaque frontière de référence (0,25 s, usage courant sur AMI)."""
    from pyannote.metrics.diarization import DiarizationErrorRate

    metric = DiarizationErrorRate(collar=2 * collar, skip_overlap=skip_overlap)  # pyannote : collar = largeur totale
    d = metric(_annotation(ref), _annotation(hyp), detailed=True)
    return {"total": d["total"], "missed": d["missed detection"], "false_alarm": d["false alarm"],
            "confusion": d["confusion"], "der": d["diarization error rate"]}


def der_from(comps: list[dict]) -> dict:
    """DER cumulé (pondéré par la durée de parole de référence) et part de chaque composante."""
    tot = sum(c["total"] for c in comps)
    out = {k: sum(c[k] for c in comps) / tot for k in ("missed", "false_alarm", "confusion")}
    out["der"] = out["missed"] + out["false_alarm"] + out["confusion"]
    return out


# --------------------------------------------------------------------------- résumé
@lru_cache(maxsize=1)
def _rouge():
    from rouge_score import rouge_scorer
    return rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"], use_stemmer=True)


def rouge(ref: str, hyp: str) -> dict:
    """F1 ROUGE-1, ROUGE-2, ROUGE-Lsum (phrases séparées par des sauts de ligne)."""
    s = _rouge().score(ref, hyp)
    return {"rouge1": s["rouge1"].fmeasure, "rouge2": s["rouge2"].fmeasure, "rougeL": s["rougeLsum"].fmeasure}


# --------------------------------------------------------------------------- statistiques
def bootstrap_ci(values, stat=np.mean, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """IC à 95 % par bootstrap percentile (rééchantillonnage des réunions)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def bootstrap_ratio_ci(num, den, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """IC d'un taux cumulé sum(num)/sum(den) (WER, DER) en rééchantillonnant les réunions."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (n, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def paired_test(a, b) -> dict:
    """Différences appariées par réunion : moyenne, IC bootstrap, test de Wilcoxon (bilatéral)."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    p = float(wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return {"mean_diff": float(d.mean()), "ci95": bootstrap_ci(d), "wins": int((d > 0).sum()),
            "losses": int((d < 0).sum()), "p_wilcoxon": p}
