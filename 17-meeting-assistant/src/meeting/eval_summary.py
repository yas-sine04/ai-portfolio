"""Évaluation des comptes rendus face aux résumés humains d'AMI (ROUGE).

python -m meeting.eval_summary dev --version v1     # mise au point des consignes : transcriptions de référence
python -m meeting.eval_summary test --asr-model small
python -m meeting.eval_summary report

Systèmes comparés sur les 12 réunions de test qui ont un résumé humain (ES2004, IS1009, TS3003) :
- llm_reference   : map-reduce sur la transcription manuelle (borne haute de la chaîne : transcription parfaite) ;
- llm_pipeline    : map-reduce sur la sortie de la chaîne complète (Whisper + diarisation) : le cas réel ;
- llm_troncature  : un seul appel sur le début de la transcription manuelle (ce qui tient dans le contexte) ;
- textrank, lead  : extraits de la transcription manuelle, à longueur égale au résumé de llm_reference.
Le résumé humain de référence est la partie « abstract » ; « complet » ajoute décisions, actions et problèmes.
"""
from __future__ import annotations

import argparse
import json
import re
import time

from . import ami, baselines, diarization as D, metrics, transcript
from .config import CACHE_DIR, DEV_MEETINGS, REPORTS_DIR, TEST_MEETINGS
from .summarize import LLM, Report, summarize

SYSTEMS = ["llm_reference", "llm_pipeline", "llm_troncature", "textrank", "lead"]


def meetings_with_summary(ms):
    return [m for m in ms if ami.has_summary(m)]


def sentences(text: str) -> str:
    """Une phrase par ligne (ROUGE-Lsum compare des phrases)."""
    return "\n".join(s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip())


def reference_transcript(m: str) -> str:
    turns = [{**t, "spk": f"Speaker {t['spk']}"} for t in ami.reference_turns(m)]
    return transcript.render(turns, timestamps=False)


def pipeline_transcript(m: str, asr_model: str) -> str:
    """Transcription de la chaîne complète, reconstruite depuis les caches (mots Whisper + diarisation réglée)."""
    from .asr import Transcript
    from .eval_asr import cache_path
    from .eval_diar import feat_path

    dev = json.loads((REPORTS_DIR / "diarisation_dev.json").read_text())["best"]
    tr = Transcript.from_dict(json.loads(cache_path(asr_model, m, False).read_text()))
    segs = D.diarize(feats=D.DiarizationFeatures.load(feat_path(m)), threshold=dev["threshold"],
                     min_cluster_frac=dev["min_cluster_frac"])
    turns, _ = transcript.rename_speakers(transcript.to_turns(transcript.assign_speakers(tr.words, segs)),
                                          prefix="Speaker")
    return transcript.render(turns, timestamps=False)


class CachedLLM(LLM):
    """LLM dont chaque appel est mis en cache sur disque (clé : consigne, schéma, budget). L'évaluation dure des
    heures sur CPU : après une interruption, elle reprend à l'appel près au lieu de la réunion près."""

    def __init__(self, cache_dir=CACHE_DIR / "llm_calls", **kw):
        super().__init__(**kw)
        self.cache_dir = cache_dir
        self.replayed_s = 0.0          # durée d'origine des appels relus du cache (pour une latence honnête)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def json(self, prompt: str, schema: dict, max_tokens: int = 900, retries: int = 2) -> tuple[dict, dict]:
        import hashlib

        key = hashlib.sha256(json.dumps([self.model, prompt, schema, max_tokens]).encode()).hexdigest()[:32]
        p = self.cache_dir / f"{key}.json"
        if p.exists():
            d = json.loads(p.read_text())
            self.replayed_s += d["latency_s"]
            return d["out"], d["usage"]
        t0 = time.perf_counter()
        out, usage = super().json(prompt, schema, max_tokens, retries)
        p.write_text(json.dumps({"out": out, "usage": usage, "latency_s": time.perf_counter() - t0}))
        return out, usage


def run_llm(tag: str, m: str, text: str, strategy: str = "map_reduce", llm: LLM | None = None,
            reuse_notes_from: str | None = None) -> Report:
    """reuse_notes_from : étiquette d'un cache dont on reprend les notes du map (identiques d'une version de la
    consigne finale à l'autre : même transcription, même consigne de map, température 0)."""
    p = CACHE_DIR / "summaries" / tag / f"{m}.json"
    if p.exists():
        return Report.from_dict(json.loads(p.read_text()))
    notes = None
    if reuse_notes_from and (q := CACHE_DIR / "summaries" / reuse_notes_from / f"{m}.json").exists():
        notes = json.loads(q.read_text())["notes"] or None
    replayed0 = getattr(llm, "replayed_s", 0.0)
    rep = summarize(text, llm=llm, lang="en", strategy=strategy, notes=notes)
    rep.latency_s += getattr(llm, "replayed_s", 0.0) - replayed0
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=1))
    print(f"{tag} {m}: {rep.llm_calls} appels, {rep.latency_s:.0f} s, {len(rep.summary.split())} mots", flush=True)
    return rep


def score(m: str, abstract: str, full: str | None = None) -> dict:
    ref = ami.summary(m)
    out = {"abstract": metrics.rouge("\n".join(ref["abstract"]), sentences(abstract)),
           "n_words": len(abstract.split())}
    if full is not None:
        ref_full = "\n".join(ref["abstract"] + ref["decisions"] + ref["actions"] + ref["problems"])
        out["complet"] = metrics.rouge(ref_full, full)
    return out


def full_text(rep: Report) -> str:
    return "\n".join([sentences(rep.summary)] + rep.decisions + rep.actions + rep.problems)


def aggregate(rows: dict[str, dict], key: str = "abstract") -> dict:
    out = {}
    for metric in ("rouge1", "rouge2", "rougeL"):
        v = [r[key][metric] for r in rows.values() if key in r]
        out[metric] = {"mean": sum(v) / len(v), "ci95": metrics.bootstrap_ci(v)}
    out["n_words_mean"] = sum(r["n_words"] for r in rows.values()) / len(rows)
    return out


def dev(version: str, strategy: str = "map_reduce") -> dict:
    ms = meetings_with_summary(DEV_MEETINGS)
    llm = CachedLLM()
    rows = {}
    if strategy == "truncate":
        version = f"{version}_troncature"
    for m in ms:
        rep = run_llm(f"dev_{version}", m, reference_transcript(m), llm=llm, strategy=strategy,
                      reuse_notes_from=None if version.startswith("v1") or strategy == "truncate" else "dev_v1")
        rows[m] = score(m, rep.summary, full_text(rep))
    res = {"version": version, "meetings": ms, "abstract": aggregate(rows), "complet": aggregate(rows, "complet"),
           "per_meeting": rows, "empty_summaries": [m for m in ms if rows[m]["n_words"] == 0]}
    path = REPORTS_DIR / "resume_dev.json"
    allv = json.loads(path.read_text()) if path.exists() else {}
    allv[version] = res
    path.write_text(json.dumps(allv, indent=1))
    a = res["abstract"]
    print(f"{version}: R1 {a['rouge1']['mean']:.3f}  R2 {a['rouge2']['mean']:.3f}  RL {a['rougeL']['mean']:.3f}"
          f"  ({a['n_words_mean']:.0f} mots)")
    return res


def test(asr_model: str) -> dict:
    ms = meetings_with_summary(TEST_MEETINGS)
    llm = CachedLLM()
    rows: dict[str, dict] = {s: {} for s in SYSTEMS}
    reps = {}
    for m in ms:
        ref_txt = reference_transcript(m)
        r = run_llm("test_llm_reference", m, ref_txt, llm=llm)
        reps[m] = r
        rows["llm_reference"][m] = score(m, r.summary, full_text(r))
        p = run_llm(f"test_llm_pipeline_{asr_model}", m, pipeline_transcript(m, asr_model), llm=llm)
        rows["llm_pipeline"][m] = score(m, p.summary, full_text(p))
        t = run_llm("test_llm_troncature", m, ref_txt, strategy="truncate", llm=llm)
        rows["llm_troncature"][m] = score(m, t.summary, full_text(t))
        budget = len(r.summary.split())
        turns = ami.reference_turns(m)
        rows["textrank"][m] = score(m, baselines.textrank(turns, budget).replace("\n", " "))
        rows["lead"][m] = score(m, baselines.lead(turns, budget).replace("\n", " "))
    res = {"meetings": ms, "asr_model": asr_model, "systems": {s: aggregate(rows[s]) for s in SYSTEMS},
           "complet": {s: aggregate(rows[s], "complet") for s in SYSTEMS if s.startswith("llm")},
           "per_meeting": rows, "tests": {}}
    for a, b in [("llm_reference", "textrank"), ("llm_reference", "lead"), ("llm_pipeline", "textrank"),
                 ("llm_reference", "llm_pipeline"), ("llm_reference", "llm_troncature")]:
        res["tests"][f"{a} vs {b}"] = {
            mt: metrics.paired_test([rows[a][m]["abstract"][mt] for m in ms], [rows[b][m]["abstract"][mt] for m in ms])
            for mt in ("rouge1", "rouge2", "rougeL")}
    calls = [reps[m].llm_calls for m in ms]
    res["llm_reference_cost"] = {"calls_mean": sum(calls) / len(calls),
                                 "latency_s_mean": sum(reps[m].latency_s for m in ms) / len(ms),
                                 "prompt_tokens_mean": sum(reps[m].prompt_tokens for m in ms) / len(ms)}
    (REPORTS_DIR / "resume_test.json").write_text(json.dumps(res, indent=1))
    for s in SYSTEMS:
        a = res["systems"][s]
        print(f"{s:15s} R1 {a['rouge1']['mean']:.3f}  R2 {a['rouge2']['mean']:.3f}  RL {a['rougeL']['mean']:.3f}"
              f"  ({a['n_words_mean']:.0f} mots)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "test"])
    ap.add_argument("--version", default="v1")
    ap.add_argument("--asr-model", default=None)
    ap.add_argument("--strategy", choices=["map_reduce", "truncate"], default="map_reduce")
    a = ap.parse_args()
    if a.cmd == "dev":
        dev(a.version, a.strategy)
    else:
        model = a.asr_model or json.loads((REPORTS_DIR / "asr_selection_dev.json").read_text())["chosen"]
        test(model)


if __name__ == "__main__":
    main()
