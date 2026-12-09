"""Évaluation de la transcription.

python -m meeting.eval_asr select            # choix du modèle sur des extraits de réunions de dev
python -m meeting.eval_asr test --model small
python -m meeting.eval_asr report

Règle de choix fixée avant toute mesure : le modèle le plus exact (WER cumulé sur les extraits de dev) dont
le facteur temps réel sur 4 cœurs est ≤ 0,5, soit une réunion d'une heure traitée en 30 min au plus.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import ami, asr, metrics
from .config import CACHE_DIR, REPORTS_DIR, SR, TEST_MEETINGS

SELECT_MEETINGS = ["ES2011a", "ES2011c", "IS1008a", "IS1008c", "TS3004a", "IB4002"]
EXCERPT_S = 600.0
MAX_RTF = 0.5
CANDIDATES = ["tiny", "base", "small", "distil-small.en"]


def cache_path(model: str, meeting: str, excerpt: bool) -> Path:
    return CACHE_DIR / "asr" / model / f"{meeting}{'_10min' if excerpt else ''}.json"


def run(model: str, meeting: str, excerpt: bool) -> asr.Transcript:
    p = cache_path(model, meeting, excerpt)
    if p.exists():
        return asr.Transcript.from_dict(json.loads(p.read_text()))
    x = ami.load_audio(meeting)
    if excerpt:
        x = x[: int(EXCERPT_S * SR)]
    tr = asr.transcribe(x, model)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(tr.to_dict()))
    return tr


def score(model: str, meetings: list[str], excerpt: bool) -> dict:
    rows = {}
    for m in meetings:
        tr = run(model, m, excerpt)
        ref = ami.reference_text(m, 0.0, EXCERPT_S) if excerpt else ami.reference_text(m)
        c = metrics.word_errors(ref, tr.text)
        rows[m] = {**c, "wer": metrics.wer_from(c), "audio_s": tr.duration_s, "compute_s": tr.compute_s}
        print(f"{model:16s} {m}  WER {rows[m]['wer']:.3f}  RTF {tr.rtf:.3f}", flush=True)
    cs = list(rows.values())
    num = [c["sub"] + c["del"] + c["ins"] for c in cs]
    den = [c["n_ref"] for c in cs]
    return {"model": model, "wer": metrics.wer_from(cs), "wer_ci95": metrics.bootstrap_ratio_ci(num, den),
            "sub": sum(c["sub"] for c in cs) / sum(den), "del": sum(c["del"] for c in cs) / sum(den),
            "ins": sum(c["ins"] for c in cs) / sum(den),
            "rtf": sum(c["compute_s"] for c in cs) / sum(c["audio_s"] for c in cs),
            "audio_h": sum(c["audio_s"] for c in cs) / 3600, "per_meeting": rows}


def select() -> dict:
    res = {m: score(m, SELECT_MEETINGS, excerpt=True) for m in CANDIDATES}
    ok = [m for m in CANDIDATES if res[m]["rtf"] <= MAX_RTF]
    chosen = min(ok, key=lambda m: res[m]["wer"]) if ok else min(CANDIDATES, key=lambda m: res[m]["rtf"])
    out = {"rule": f"WER minimal parmi les modèles de RTF <= {MAX_RTF}", "meetings": SELECT_MEETINGS,
           "excerpt_s": EXCERPT_S, "chosen": chosen, "results": res}
    (REPORTS_DIR / "asr_selection_dev.json").write_text(json.dumps(out, indent=1))
    for m in CANDIDATES:
        print(f"{m:16s} WER {res[m]['wer']:.3f} {res[m]['wer_ci95']}  RTF {res[m]['rtf']:.3f}")
    print("modèle retenu :", chosen)
    return out


def test(model: str) -> dict:
    res = score(model, TEST_MEETINGS, excerpt=False)
    series = {}
    for s in ("ES", "IS", "TS", "EN"):
        cs = [v for k, v in res["per_meeting"].items() if k.startswith(s)]
        series[s] = metrics.wer_from(cs)
    res["by_series"] = series
    REPORTS_DIR.mkdir(exist_ok=True, parents=True)
    (REPORTS_DIR / f"asr_test_{model}.json").write_text(json.dumps(res, indent=1))
    print(f"{model}: WER {res['wer']:.3f} {res['wer_ci95']}  RTF {res['rtf']:.3f}  {series}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "test"])
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    if a.cmd == "select":
        select()
    else:
        model = a.model or json.loads((REPORTS_DIR / "asr_selection_dev.json").read_text())["chosen"]
        test(model)


if __name__ == "__main__":
    main()
