"""Évaluation de la diarisation (DER) et de la transcription attribuée (cpWER).

python -m meeting.eval_diar vad                      # réglage de la détection de parole sur le dev
python -m meeting.eval_diar features --split dev     # VAD + empreintes, mises en cache
python -m meeting.eval_diar tune                     # réglage du seuil sur les 18 réunions de dev
python -m meeting.eval_diar features --split test
python -m meeting.eval_diar test [--asr-model small]

Méthodes comparées sur le test :
- une_personne : toute la parole détectée attribuée à un seul locuteur (référence naïve) ;
- seuil_dev : regroupement avec le seuil choisi sur le dev, nombre de locuteurs estimé ;
- oracle_k : regroupement avec le vrai nombre de locuteurs (borne : information inconnue en pratique).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np

from . import ami, diarization as D, metrics, transcript
from .config import CACHE_DIR, DEV_MEETINGS, REPORTS_DIR, TEST_MEETINGS

COLLAR = 0.25
THRESHOLDS = [round(x, 2) for x in np.arange(0.40, 1.01, 0.05)]
MIN_FRACS = [0.0, 0.02, 0.05]


VAD_GRID = {"threshold": [0.2, 0.3, 0.4, 0.5, 0.6], "min_silence_s": [0.1, 0.3, 0.6, 1.0, 1.5],
            "pad_s": [0.05, 0.1, 0.2, 0.3]}


def feat_path(m: str):
    return CACHE_DIR / "diar" / f"{m}.npz"


def probs(m: str, audio=None) -> np.ndarray:
    p = CACHE_DIR / "vad" / f"{m}.npy"
    if p.exists():
        return np.load(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    pr = D.speech_probs(ami.load_audio(m) if audio is None else audio)
    np.save(p, pr)
    return pr


def tune_vad() -> dict:
    """Détection de parole seule : (parole manquée + fausse alarme) / parole de référence, cumulé sur le dev.
    L'hypothèse « une personne » isole la détection (la confusion de locuteur n'intervient pas dans ce score)."""
    refs = {m: ami.reference_diarization(m) for m in DEV_MEETINGS}
    pr = {m: probs(m) for m in DEV_MEETINGS}
    grid = []
    for thr, sil, pad in itertools.product(*VAD_GRID.values()):
        comps = []
        for m in DEV_MEETINGS:
            reg = D.regions_from_probs(pr[m], thr, sil, pad)
            comps.append(metrics.der_components(refs[m], [(a, b, "S") for a, b in reg], collar=COLLAR))
        pooled = metrics.der_from(comps)
        grid.append({"threshold": thr, "min_silence_s": sil, "pad_s": pad, "missed": pooled["missed"],
                     "false_alarm": pooled["false_alarm"], "detection_error": pooled["missed"] + pooled["false_alarm"]})
        print(grid[-1], flush=True)
    best = min(grid, key=lambda g: g["detection_error"])
    default = next(g for g in grid if (g["threshold"], g["min_silence_s"], g["pad_s"]) == (0.5, 0.3, 0.1))
    out = {"collar": COLLAR, "meetings": DEV_MEETINGS, "best": best, "reglage_initial": default, "grid": grid}
    (REPORTS_DIR / "vad_dev.json").write_text(json.dumps(out, indent=1))
    print("retenu :", best, "\ninitial :", default)
    return out


def compute_features(meetings: list[str]) -> None:
    (CACHE_DIR / "diar").mkdir(parents=True, exist_ok=True)
    timing = {}
    tp = CACHE_DIR / "diar" / "timing.json"
    if tp.exists():
        timing = json.loads(tp.read_text())
    for m in meetings:
        if feat_path(m).exists():
            continue
        x = ami.load_audio(m)
        t0 = time.perf_counter()
        f = D.features(x, probs(m, x))
        timing[m] = {"audio_s": len(x) / 16000, "compute_s": time.perf_counter() - t0, "windows": len(f.windows)}
        f.save(feat_path(m))
        tp.write_text(json.dumps(timing, indent=1))
        print(m, timing[m], flush=True)


def evaluate(meetings, method: str, threshold=None, min_frac=0.0, collar=COLLAR) -> dict:
    comps, n_spk = {}, {}
    for m in meetings:
        f = D.DiarizationFeatures.load(feat_path(m))
        ref = ami.reference_diarization(m)
        if method == "une_personne":
            hyp = D.single_speaker(f)
        elif method == "oracle_k":
            hyp = D.diarize(feats=f, n_speakers=len({s for *_, s in ref}))
        else:
            hyp = D.diarize(feats=f, threshold=threshold, min_cluster_frac=min_frac)
        comps[m] = metrics.der_components(ref, hyp, collar=collar)
        n_spk[m] = (len({s for *_, s in hyp}), len({s for *_, s in ref}))
    pooled = metrics.der_from(list(comps.values()))
    num = [c["missed"] + c["false_alarm"] + c["confusion"] for c in comps.values()]
    den = [c["total"] for c in comps.values()]
    pooled["der_ci95"] = metrics.bootstrap_ratio_ci(num, den)
    pooled["n_speakers"] = n_spk
    pooled["per_meeting_der"] = {m: c["der"] for m, c in comps.items()}
    return pooled


def tune() -> dict:
    grid = []
    for thr, mf in itertools.product(THRESHOLDS, MIN_FRACS):
        r = evaluate(DEV_MEETINGS, "seuil", thr, mf)
        exact = sum(h == t for h, t in r["n_speakers"].values())
        grid.append({"threshold": thr, "min_cluster_frac": mf, "der": r["der"], "confusion": r["confusion"],
                     "n_speakers_exact": exact})
        print(f"seuil {thr:.2f} min_frac {mf:.2f}  DER {r['der']:.3f}  conf {r['confusion']:.3f}  "
              f"nb locuteurs exact {exact}/{len(DEV_MEETINGS)}", flush=True)
    best = min(grid, key=lambda g: g["der"])
    out = {"collar": COLLAR, "meetings": DEV_MEETINGS, "best": best, "grid": grid,
           "une_personne": evaluate(DEV_MEETINGS, "une_personne"), "oracle_k": evaluate(DEV_MEETINGS, "oracle_k")}
    (REPORTS_DIR / "diarisation_dev.json").write_text(json.dumps(out, indent=1))
    print("retenu :", best)
    return out


def cp_wer(meetings, asr_model: str, diar: dict[str, list]) -> dict:
    """cpWER : mots Whisper attribués aux locuteurs de la diarisation donnée, comparés au texte de référence
    de chaque locuteur."""
    from .eval_asr import cache_path
    from .asr import Transcript

    rows = {}
    for m in meetings:
        tr = Transcript.from_dict(json.loads(cache_path(asr_model, m, False).read_text()))
        words = transcript.assign_speakers(tr.words, diar[m])
        c = metrics.cp_word_errors(ami.reference_speaker_text(m), transcript.speaker_text(words))
        c.pop("mapping")
        rows[m] = c
    cs = list(rows.values())
    num = [c["sub"] + c["del"] + c["ins"] for c in cs]
    den = [c["n_ref"] for c in cs]
    return {"cpwer": metrics.wer_from(cs), "cpwer_ci95": metrics.bootstrap_ratio_ci(num, den),
            "per_meeting": {m: metrics.wer_from(c) for m, c in rows.items()}}


def test(asr_model: str | None) -> dict:
    dev = json.loads((REPORTS_DIR / "diarisation_dev.json").read_text())["best"]
    thr, mf = dev["threshold"], dev["min_cluster_frac"]
    out = {"collar": COLLAR, "threshold": thr, "min_cluster_frac": mf, "meetings": TEST_MEETINGS, "methods": {}}
    for name, kw in [("une_personne", {}), ("seuil_dev", {"threshold": thr, "min_frac": mf}), ("oracle_k", {})]:
        method = "seuil" if name == "seuil_dev" else name
        r = evaluate(TEST_MEETINGS, method, **kw)
        r0 = evaluate(TEST_MEETINGS, method, collar=0.0, **kw)
        r["der_sans_tolerance"] = r0["der"]
        out["methods"][name] = r
        print(f"{name:13s} DER {r['der']:.3f} {tuple(round(x, 3) for x in r['der_ci95'])}  manquée {r['missed']:.3f}"
              f"  fausse alarme {r['false_alarm']:.3f}  confusion {r['confusion']:.3f}  (sans tolérance {r0['der']:.3f})")
    timing = json.loads((CACHE_DIR / "diar" / "timing.json").read_text())
    tt = [timing[m] for m in TEST_MEETINGS if m in timing]
    out["rtf"] = sum(t["compute_s"] for t in tt) / sum(t["audio_s"] for t in tt) if tt else None

    if asr_model:
        hyps = {}
        for m in TEST_MEETINGS:
            f = D.DiarizationFeatures.load(feat_path(m))
            hyps.setdefault("une_personne", {})[m] = D.single_speaker(f)
            hyps.setdefault("seuil_dev", {})[m] = D.diarize(feats=f, threshold=thr, min_cluster_frac=mf)
            hyps.setdefault("reference", {})[m] = ami.reference_diarization(m)
        out["cpwer"] = {k: cp_wer(TEST_MEETINGS, asr_model, v) for k, v in hyps.items()}
        out["cpwer_asr_model"] = asr_model
        cp = out["cpwer"]
        out["cpwer_tests"] = {f"seuil_dev vs {k}": metrics.paired_test(
            [cp["seuil_dev"]["per_meeting"][m] for m in TEST_MEETINGS], [cp[k]["per_meeting"][m] for m in TEST_MEETINGS])
            for k in ("reference", "une_personne")}
        for k, v in out["cpwer"].items():
            print(f"cpWER {k:13s} {v['cpwer']:.3f} {tuple(round(x, 3) for x in v['cpwer_ci95'])}")
        for k, v in out["cpwer_tests"].items():
            print(f"{k}: diff {v['mean_diff']:+.3f} {tuple(round(x, 3) for x in v['ci95'])} p={v['p_wilcoxon']:.2g}")
    (REPORTS_DIR / "diarisation_test.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["vad", "features", "tune", "test"])
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--asr-model", default=None)
    a = ap.parse_args()
    if a.cmd == "vad":
        tune_vad()
    elif a.cmd == "features":
        compute_features(DEV_MEETINGS if a.split == "dev" else TEST_MEETINGS)
    elif a.cmd == "tune":
        tune()
    else:
        test(a.asr_model)


if __name__ == "__main__":
    main()
