"""Chaîne complète pour un fichier audio : parole → mots horodatés → locuteurs → tours → compte rendu."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import asr, diarization, transcript
from .ami import load_audio
from .config import SR, WHISPER_MODEL

# Réglages de diarisation choisis sur les 18 réunions de dev AMI (voir reports/diarisation_dev.json).
DIAR_THRESHOLD = 0.7
DIAR_MIN_CLUSTER_FRAC = 0.02


@dataclass
class MeetingResult:
    turns: list[dict] = field(default_factory=list)
    speakers: dict[str, str] = field(default_factory=dict)
    report: object = None
    language: str = ""
    duration_s: float = 0.0
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def transcript_text(self) -> str:
        return transcript.render(self.turns)


def process(audio: np.ndarray | str | Path, whisper_model: str = WHISPER_MODEL, language: str | None = None,
            n_speakers: int | None = None, summary_lang: str = "fr", summarize: bool = True,
            llm=None, progress=None) -> MeetingResult:
    """progress : fonction facultative (fraction, message) appelée à chaque étape (barre de l'application)."""
    say = progress or (lambda f, m: None)
    if not isinstance(audio, np.ndarray):
        audio = load_audio(audio)
    res = MeetingResult(duration_s=len(audio) / SR)

    say(0.05, "Transcription (Whisper)…")
    t0 = time.perf_counter()
    tr = asr.transcribe(audio, whisper_model, language=language)
    res.language = tr.language
    res.timings["transcription_s"] = time.perf_counter() - t0

    say(0.55, "Diarisation (qui parle quand)…")
    t0 = time.perf_counter()
    segs = diarization.diarize(audio, threshold=DIAR_THRESHOLD, n_speakers=n_speakers,
                               min_cluster_frac=DIAR_MIN_CLUSTER_FRAC)
    res.timings["diarisation_s"] = time.perf_counter() - t0

    words = transcript.assign_speakers(tr.words, segs)
    res.turns, res.speakers = transcript.rename_speakers(transcript.to_turns(words))

    if summarize and res.turns:
        from .summarize import summarize as run_summary
        say(0.75, "Compte rendu (LLM)…")
        t0 = time.perf_counter()
        res.report = run_summary(transcript.render(res.turns, timestamps=False), llm=llm, lang=summary_lang)
        res.timings["resume_s"] = time.perf_counter() - t0
    say(1.0, "Terminé")
    return res
