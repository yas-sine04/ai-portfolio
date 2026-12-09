"""Transcription avec faster-whisper (CTranslate2, int8 sur CPU), horodatage au niveau du mot."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import SR, THREADS, WHISPER_DIR

# Nom court → dossier du modèle converti (dépôts Systran/faster-*whisper-* sur Hugging Face, licence MIT).
MODELS = {
    "tiny": "faster-whisper-tiny",
    "base": "faster-whisper-base",
    "small": "faster-whisper-small",
    "distil-small.en": "faster-distil-whisper-small.en",
}


@dataclass
class Transcript:
    words: list[dict] = field(default_factory=list)       # {start, end, text, prob}
    segments: list[dict] = field(default_factory=list)    # {start, end, text}
    language: str = ""
    duration_s: float = 0.0
    compute_s: float = 0.0

    @property
    def text(self) -> str:
        return " ".join(s["text"].strip() for s in self.segments).strip()

    @property
    def rtf(self) -> float:
        """Facteur temps réel : secondes de calcul par seconde d'audio."""
        return self.compute_s / self.duration_s if self.duration_s else float("nan")

    def to_dict(self) -> dict:
        return {"words": self.words, "segments": self.segments, "language": self.language,
                "duration_s": self.duration_s, "compute_s": self.compute_s}

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        return cls(**d)


def model_path(name: str) -> str:
    """Dossier local si présent, sinon identifiant Hugging Face (téléchargé au premier usage)."""
    folder = MODELS.get(name, name)
    p = Path(WHISPER_DIR) / folder
    return str(p) if p.exists() else f"Systran/{folder}"


@lru_cache(maxsize=2)
def load_model(name: str, threads: int = THREADS):
    from faster_whisper import WhisperModel
    return WhisperModel(model_path(name), device="cpu", compute_type="int8", cpu_threads=threads)


def transcribe(audio: np.ndarray, model: str = "small", language: str | None = "en", beam_size: int = 5,
               vad: bool = True, word_timestamps: bool = True, threads: int = THREADS) -> Transcript:
    """Transcrit un signal 16 kHz. language=None : détection automatique (utile dans l'application)."""
    m = load_model(model, threads)
    t0 = time.perf_counter()
    segs, info = m.transcribe(audio, language=language, beam_size=beam_size, vad_filter=vad,
                              word_timestamps=word_timestamps, condition_on_previous_text=False)
    out = Transcript(language=info.language, duration_s=len(audio) / SR)
    for s in segs:   # générateur : le calcul a lieu pendant l'itération
        out.segments.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()})
        for w in s.words or []:
            out.words.append({"start": round(w.start, 2), "end": round(w.end, 2), "text": w.word.strip(),
                              "prob": round(w.probability, 3)})
    out.compute_s = time.perf_counter() - t0
    return out
