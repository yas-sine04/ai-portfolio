"""Compte rendu structuré par un LLM local (API compatible OpenAI : llama.cpp, vLLM, Ollama…).

Une réunion de 30 min fait 5 000 à 9 000 mots, soit plus que le contexte de 8 192 jetons du modèle local.
Stratégie map-reduce :
- map : la transcription est découpée en blocs de tours de parole (≤ CHUNK_WORDS mots) ; pour chaque bloc,
  le LLM extrait des notes (points abordés, décisions, actions, problèmes) en JSON ;
- reduce : un dernier appel rédige le compte rendu à partir de toutes les notes.
Une réunion assez courte pour tenir dans un bloc est résumée en un seul appel.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_CONTEXT_TOKENS as LLM_CTX, LLM_MODEL

CHUNK_WORDS = 2500
# v2 (choisie sur le dev) : en v1, budget de 900 jetons et listes non bornées ; sur 2 réunions de dev sur 14, le
# JSON final était coupé (listes de « problèmes » trop longues) et le compte rendu vide.
MAX_ITEMS = 6
REPORT_MAX_TOKENS = 1500
TRUNCATE_WORDS = 4800   # ablation « troncature » : ≤ 6 210 jetons de consigne mesurés sur le dev, + 1 500 de réponse < 8 192

LANG = {
    "en": "English",
    "fr": "French",
}

NOTES_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "array", "items": {"type": "string"}} for k in
                   ("points", "decisions", "actions", "problems")},
    "required": ["points", "decisions", "actions", "problems"],
}
REPORT_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"},
                   **{k: {"type": "array", "items": {"type": "string"}} for k in ("decisions", "actions", "problems")}},
    "required": ["summary", "decisions", "actions", "problems"],
}

MAP_PROMPT = """You are taking notes on a meeting. Below is part {i} of {n} of an automatic transcript \
(speaker labels may be imperfect, the transcription may contain errors).

Extract, in {lang}, as short factual sentences:
- "points": the main topics discussed and what was said about them (who presented what, options considered);
- "decisions": what the group agreed on or decided (empty list if none);
- "actions": tasks someone has to do after the meeting, with who if known (empty list if none);
- "problems": issues, constraints, disagreements or open questions raised (empty list if none).
Only use information present in the transcript. Answer with a JSON object only.

Transcript:
{text}"""

REDUCE_PROMPT = """Below are notes taken on successive parts of one meeting, in order.

Write the meeting minutes in {lang}, as a JSON object with:
- "summary": one paragraph of {n_sent} sentences, in the past tense, describing what happened in the meeting \
from beginning to end (purpose, who presented what, main discussions, outcome). Refer to people by their \
role or label as in the notes;
- "decisions": the decisions made (merge duplicates; empty list if none);
- "actions": the follow-up tasks, with who if known (merge duplicates; empty list if none);
- "problems": the issues or open questions raised (merge duplicates; empty list if none).
Each list has at most {max_items} items, the most important ones, each a short sentence.
Only use information present in the notes. Answer with a JSON object only.

Notes:
{notes}"""

DIRECT_PROMPT = """Below is the automatic transcript of a meeting (speaker labels may be imperfect, \
the transcription may contain errors).

Write the meeting minutes in {lang}, as a JSON object with:
- "summary": one paragraph of {n_sent} sentences, in the past tense, describing what happened in the meeting \
from beginning to end (purpose, who presented what, main discussions, outcome);
- "decisions": the decisions made (empty list if none);
- "actions": the follow-up tasks, with who if known (empty list if none);
- "problems": the issues or open questions raised (empty list if none).
Each list has at most {max_items} items, the most important ones, each a short sentence.
Only use information present in the transcript. Answer with a JSON object only.

Transcript:
{text}"""


@dataclass
class Report:
    summary: str = ""
    decisions: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)     # sorties du map (traçabilité)
    llm_calls: int = 0
    truncated_calls: int = 0                            # réponses coupées par max_tokens (relancées)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, d: dict) -> "Report":
        return cls(**d)

    def markdown(self, title: str = "Compte rendu de réunion", fr: bool = True) -> str:
        h = ("Résumé", "Décisions", "Actions", "Points ouverts") if fr else ("Summary", "Decisions", "Actions", "Problems")
        none = "_Aucun(e)._" if fr else "_None._"
        parts = [f"# {title}", "", f"## {h[0]}", "", self.summary or none]
        for head, items in zip(h[1:], (self.decisions, self.actions, self.problems)):
            parts += ["", f"## {head}", ""] + ([f"- {x}" for x in items] or [none])
        return "\n".join(parts) + "\n"


class LLM:
    """Client minimal /chat/completions avec sortie JSON contrainte par schéma (grammaire côté llama.cpp)."""

    def __init__(self, base_url: str = LLM_BASE_URL, model: str = LLM_MODEL, api_key: str = LLM_API_KEY,
                 timeout: float = 900.0):
        self.base_url, self.model = base_url.rstrip("/"), model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        local = urlparse(self.base_url).hostname in ("127.0.0.1", "localhost")
        self.http = httpx.Client(timeout=timeout, headers=headers, trust_env=not local)

    def json(self, prompt: str, schema: dict, max_tokens: int = 900, retries: int = 2) -> tuple[dict, dict]:
        """Réponse JSON + usage. Une réponse coupée par max_tokens (JSON incomplet, donc illisible) est relancée
        une fois avec un budget doublé ; usage["truncated"] compte ces coupures."""
        out, usage = self._json_once(prompt, schema, max_tokens, retries)
        room = LLM_CTX - usage.get("prompt_tokens", 0) - 16           # ne pas dépasser le contexte du serveur
        if usage.get("finish_reason") == "length" and room > max_tokens:
            out2, usage2 = self._json_once(prompt, schema, min(2 * max_tokens, room), retries)
            for k in ("prompt_tokens", "completion_tokens"):
                usage2[k] = usage2.get(k, 0) + usage.get(k, 0)
            usage2["truncated"] = 1 + (usage2.get("finish_reason") == "length")
            usage2["calls"] = 2
            return out2, usage2
        return out, usage

    def _json_once(self, prompt: str, schema: dict, max_tokens: int, retries: int) -> tuple[dict, dict]:
        body = {"model": self.model, "temperature": 0.0, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}}
        for attempt in range(retries + 1):
            try:
                r = self.http.post(f"{self.base_url}/chat/completions", json=body)
                if r.status_code >= 500 and attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                r.raise_for_status()
                break
            except httpx.TransportError:
                if attempt == retries:
                    raise
                time.sleep(2 * (attempt + 1))
        d = r.json()
        c = d["choices"][0]
        usage = {**d.get("usage", {}), "finish_reason": c.get("finish_reason")}
        return parse_json(c["message"].get("content") or ""), usage


def parse_json(text: str) -> dict:
    """Premier objet JSON du texte (tolère un bloc ```json ou du texte autour)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def _strings(x) -> list[str]:
    if isinstance(x, str):
        x = [x]
    return [" ".join(str(s).split()) for s in (x or []) if str(s).strip()]


def chunk_lines(lines: list[str], max_words: int = CHUNK_WORDS) -> list[str]:
    """Blocs de lignes entières (on ne coupe jamais un tour de parole) d'au plus max_words mots."""
    chunks, cur, n = [], [], 0
    for line in lines:
        k = len(line.split())
        if cur and n + k > max_words:
            chunks.append("\n".join(cur))
            cur, n = [], 0
        cur.append(line)
        n += k
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def n_sentences(n_words: int) -> str:
    """Longueur visée du résumé selon la durée de la réunion (les résumés AMI font 4 à 10 phrases)."""
    return "4 to 6" if n_words < 3000 else "6 to 8" if n_words < 7000 else "8 to 10"


def summarize(transcript: str, llm: LLM | None = None, lang: str = "en", max_words: int = CHUNK_WORDS,
              strategy: str = "map_reduce", notes: list[dict] | None = None) -> Report:
    """strategy : 'map_reduce' (par défaut) ou 'truncate' (début de la transcription seulement, ablation).
    notes : sorties du map déjà calculées (même transcription, même consigne) : seule l'étape reduce est refaite."""
    llm = llm or LLM()
    language = LANG.get(lang, lang)
    lines = [l for l in transcript.splitlines() if l.strip()]
    total_words = sum(len(l.split()) for l in lines)
    chunks = chunk_lines(lines, max_words)
    rep = Report()
    t0 = time.perf_counter()

    def call(prompt, schema, max_tokens):
        out, usage = llm.json(prompt, schema, max_tokens)
        rep.llm_calls += usage.get("calls", 1)
        rep.truncated_calls += usage.get("truncated", 0)
        rep.prompt_tokens += usage.get("prompt_tokens", 0)
        rep.completion_tokens += usage.get("completion_tokens", 0)
        return out

    if strategy == "truncate":
        chunks = chunk_lines(lines, TRUNCATE_WORDS)[:1]
    if len(chunks) == 1:
        out = call(DIRECT_PROMPT.format(lang=language, n_sent=n_sentences(total_words), text=chunks[0],
                                        max_items=MAX_ITEMS), REPORT_SCHEMA, REPORT_MAX_TOKENS)
    else:
        if notes is not None:
            rep.notes = [dict(n) for n in notes]
        else:
            for i, ch in enumerate(chunks, 1):
                n = call(MAP_PROMPT.format(i=i, n=len(chunks), lang=language, text=ch), NOTES_SCHEMA, 700)
                rep.notes.append({k: _strings(n.get(k)) for k in ("points", "decisions", "actions", "problems")})
        notes_txt = "\n\n".join(
            f"Part {i}:\n" + "\n".join(f"- [{k}] {s}" for k in ("points", "decisions", "actions", "problems")
                                       for s in n[k])
            for i, n in enumerate(rep.notes, 1))
        out = call(REDUCE_PROMPT.format(lang=language, n_sent=n_sentences(total_words), notes=notes_txt,
                                        max_items=MAX_ITEMS), REPORT_SCHEMA, REPORT_MAX_TOKENS)
    rep.summary = " ".join(str(out.get("summary", "")).split())
    rep.decisions, rep.actions, rep.problems = (_strings(out.get(k)) for k in ("decisions", "actions", "problems"))
    rep.latency_s = time.perf_counter() - t0
    return rep
