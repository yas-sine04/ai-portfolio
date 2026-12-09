"""Fusion transcription + diarisation : chaque mot reçoit le locuteur du segment qui le recouvre le plus."""
from __future__ import annotations

import bisect


def assign_speakers(words: list[dict], segments: list[tuple], max_snap_s: float = 1.0) -> list[dict]:
    """Ajoute 'spk' à chaque mot. Sans recouvrement, prend le segment le plus proche (à moins de max_snap_s),
    sinon le locuteur du mot précédent."""
    segs = sorted(segments)
    starts = [s for s, _, _ in segs]
    max_len = max((e - s for s, e, _ in segs), default=0.0)
    out, prev = [], None
    for w in words:
        a, b = w["start"], max(w["end"], w["start"] + 0.01)
        i = bisect.bisect_right(starts, b + max_snap_s)
        # un segment qui recouvre le mot (ou en est à moins de max_snap_s) commence après a - max_len - max_snap_s :
        # avec des segments qui se chevauchent (référence AMI), il peut y en avoir beaucoup entre lui et le mot.
        j = bisect.bisect_left(starts, a - max_len - max_snap_s)
        best_ov, best_gap, by_ov, by_gap = 0.0, float("inf"), None, None
        for s, e, spk in segs[j:i]:
            ov = min(b, e) - max(a, s)
            if ov > best_ov:
                best_ov, by_ov = ov, spk
            gap = max(s - b, a - e)
            if ov <= 0 and gap < best_gap:
                best_gap, by_gap = gap, spk
        best = by_ov or (by_gap if best_gap <= max_snap_s else None)
        spk = best or prev or "SPK_0"
        out.append({**w, "spk": spk})
        prev = spk
    return out


def to_turns(words: list[dict], gap_s: float = 1.0) -> list[dict]:
    """Regroupe des mots attribués en tours {spk, start, end, text}."""
    turns: list[dict] = []
    for w in words:
        t = turns[-1] if turns else None
        if t is None or t["spk"] != w["spk"] or w["start"] - t["end"] > gap_s:
            turns.append({"spk": w["spk"], "start": w["start"], "end": w["end"], "text": w["text"]})
        else:
            t["text"] += " " + w["text"]
            t["end"] = w["end"]
    return turns


def speaker_text(words: list[dict]) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    for w in words:
        out.setdefault(w["spk"], []).append(w["text"])
    return {k: " ".join(v) for k, v in out.items()}


def rename_speakers(turns: list[dict], prefix: str = "Locuteur") -> tuple[list[dict], dict[str, str]]:
    """SPK_3 → « Locuteur A »… dans l'ordre de première prise de parole (lisible dans un compte rendu)."""
    names: dict[str, str] = {}
    for t in turns:
        if t["spk"] not in names:
            names[t["spk"]] = f"{prefix} {chr(ord('A') + len(names))}" if len(names) < 26 else t["spk"]
    return [{**t, "spk": names[t["spk"]]} for t in turns], names


def fmt_time(s: float) -> str:
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render(turns: list[dict], timestamps: bool = True) -> str:
    """Transcription lisible, une ligne par tour : « [00:01:23] Locuteur A : texte »."""
    lines = []
    for t in turns:
        head = f"[{fmt_time(t['start'])}] " if timestamps else ""
        lines.append(f"{head}{t['spk']} : {t['text'].strip()}")
    return "\n".join(lines)
