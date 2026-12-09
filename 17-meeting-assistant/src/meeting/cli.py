"""meeting-notes réunion.wav [-o compte_rendu.md] : compte rendu complet en ligne de commande."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .asr import MODELS
from .config import WHISPER_MODEL


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Transcription, diarisation et compte rendu d'une réunion.")
    ap.add_argument("audio", type=Path, help="fichier audio (wav, flac, mp3, m4a…)")
    ap.add_argument("-o", "--output", type=Path, help="fichier Markdown (par défaut : à côté de l'audio)")
    ap.add_argument("--whisper", default=WHISPER_MODEL, choices=sorted(MODELS), help="modèle Whisper")
    ap.add_argument("--langue-audio", default=None, help="code langue (en, fr…) ; détectée si absent")
    ap.add_argument("--locuteurs", type=int, default=None, help="nombre de locuteurs s'il est connu")
    ap.add_argument("--langue-cr", default="fr", choices=["fr", "en"], help="langue du compte rendu")
    ap.add_argument("--sans-resume", action="store_true", help="transcription seule (pas de LLM)")
    ap.add_argument("--json", action="store_true", help="écrit aussi le résultat complet en JSON")
    a = ap.parse_args(argv)

    if not a.audio.exists():
        print(f"Fichier introuvable : {a.audio}", file=sys.stderr)
        return 2
    from .pipeline import process

    res = process(a.audio, a.whisper, a.langue_audio, a.locuteurs, a.langue_cr, summarize=not a.sans_resume,
                  progress=lambda f, m: print(f"[{f:4.0%}] {m}", file=sys.stderr))
    fr = a.langue_cr == "fr"
    md = res.report.markdown(fr=fr) if res.report else "# Transcription\n"
    md += ("\n## Transcription\n\n" if fr else "\n## Transcript\n\n") + res.transcript_text + "\n"
    out = a.output or a.audio.with_suffix(".md")
    out.write_text(md, encoding="utf-8")
    if a.json:
        d = {"duree_s": res.duration_s, "langue": res.language, "temps": res.timings, "tours": res.turns,
             "compte_rendu": res.report.to_dict() if res.report else None}
        out.with_suffix(".json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    n_spk = len(res.speakers)
    print(f"{res.duration_s / 60:.1f} min d'audio, {n_spk} locuteur(s), {len(res.turns)} tours → {out}",
          file=sys.stderr)
    print(f"Temps : " + ", ".join(f"{k} {v:.0f} s" for k, v in res.timings.items()), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
