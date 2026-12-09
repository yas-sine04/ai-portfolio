"""Corpus AMI : audio des réunions (parquets Hugging Face) et annotations officielles (NXT 1.6.2).

Références construites ici, toutes depuis les annotations manuelles :
- texte de référence pour le WER : les mots <w> de tous les locuteurs, dans l'ordre du temps ;
- tours de parole de référence (texte attribué à A, B, C, D) pour le cpWER et pour résumer « à transcription parfaite » ;
- diarisation de référence : intervalles des mots de chaque locuteur, fusionnés quand l'écart est inférieur à 0,5 s ;
- résumés humains (abstractive) : abstract, decisions, actions, problems.
"""
from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import AMI_HF_DIR, AMI_MANUAL_DIR, AUDIO_DIR, SR

NITE = "{http://nite.sourceforge.net/}"
MERGE_GAP_S = 0.5      # écart maximal entre deux mots d'un locuteur fusionnés en un même segment de parole
TURN_GAP_S = 1.0       # silence au-delà duquel un nouveau tour commence pour un même locuteur


# --------------------------------------------------------------------------- audio
def parquet_index(hf_dir: Path = AMI_HF_DIR) -> dict[str, tuple[str, int, int]]:
    """{réunion: (fichier, groupe de lignes, ligne)} sans décoder l'audio."""
    import pyarrow.parquet as pq

    out = {}
    for f in sorted(hf_dir.glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            for i, row in enumerate(pf.read_row_group(g, columns=["audio.path"]).to_pylist()):
                out[row["audio"]["path"].split(".")[0]] = (f.name, g, i)
    return out


def extract_audio(meetings: list[str], hf_dir: Path = AMI_HF_DIR, out_dir: Path = AUDIO_DIR) -> list[Path]:
    """Écrit chaque réunion en FLAC 16 kHz mono (une seule lecture par groupe de lignes)."""
    import pyarrow.parquet as pq
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    idx = parquet_index(hf_dir)
    todo = [m for m in meetings if not (out_dir / f"{m}.flac").exists()]
    groups: dict[tuple[str, int], list[str]] = {}
    for m in todo:
        f, g, _ = idx[m]
        groups.setdefault((f, g), []).append(m)
    for (f, g), ms in groups.items():
        table = pq.ParquetFile(hf_dir / f).read_row_group(g, columns=["audio"])
        for m in ms:
            b = table.slice(idx[m][2], 1).to_pylist()[0]["audio"]["bytes"]
            x, sr = sf.read(io.BytesIO(b), dtype="float32")
            assert sr == SR, (m, sr)
            sf.write(out_dir / f"{m}.flac", x, SR, subtype="PCM_16")
        del table
    return [out_dir / f"{m}.flac" for m in meetings]


def load_audio(path_or_meeting: str | Path) -> np.ndarray:
    """Audio mono float32 à 16 kHz (rééchantillonné si besoin)."""
    import soundfile as sf

    p = Path(path_or_meeting)
    if not p.exists():
        p = AUDIO_DIR / f"{path_or_meeting}.flac"
    try:
        x, sr = sf.read(p, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        # libsndfile ne lit ni le m4a/AAC ni les vidéos : on décode alors avec PyAV (FFmpeg), installé avec
        # faster-whisper, et on rééchantillonne en mono 16 kHz.
        return _decode_av(p)
    x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def _decode_av(p: Path) -> np.ndarray:
    import av

    res = av.AudioResampler(format="flt", layout="mono", rate=SR)
    chunks = []
    with av.open(str(p)) as c:
        for frame in c.decode(audio=0):
            chunks += [f.to_ndarray().reshape(-1) for f in res.resample(frame)]
    chunks += [f.to_ndarray().reshape(-1) for f in res.resample(None)]
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


# --------------------------------------------------------------------------- annotations
def _letters(meeting: str, manual: Path) -> list[str]:
    return sorted(p.name.split(".")[1] for p in (manual / "words").glob(f"{meeting}.*.words.xml"))


@lru_cache(maxsize=64)
def words(meeting: str, manual: Path = AMI_MANUAL_DIR) -> tuple[dict, ...]:
    """Tous les mots <w> de la réunion, triés par début : {start, end, spk, text, punc}."""
    out = []
    for spk in _letters(meeting, manual):
        root = ET.parse(manual / "words" / f"{meeting}.{spk}.words.xml").getroot()
        last = 0.0
        for el in root:
            if el.tag != "w":
                continue
            st, en = el.get("starttime"), el.get("endtime")
            # Quelques mots n'ont pas d'horodatage : on reprend celui du mot précédent du même locuteur.
            start = float(st) if st is not None else last
            end = float(en) if en is not None else start
            last = end
            out.append({"start": start, "end": end, "spk": spk, "text": el.text or "",
                        "punc": el.get("punc") == "true", "timed": st is not None})
    out.sort(key=lambda w: (w["start"], w["end"]))
    return tuple(out)


def reference_text(meeting: str, t0: float | None = None, t1: float | None = None,
                   manual: Path = AMI_MANUAL_DIR) -> str:
    """Texte de référence pour le WER (ponctuation exclue), éventuellement restreint à [t0, t1]."""
    ws = [w for w in words(meeting, manual) if not w["punc"]]
    if t0 is not None:
        ws = [w for w in ws if w["start"] >= t0 and w["end"] <= t1]
    return " ".join(w["text"] for w in ws)


def reference_turns(meeting: str, manual: Path = AMI_MANUAL_DIR) -> list[dict]:
    """Tours de parole {spk, start, end, text}, triés par début.

    Les mots sont d'abord regroupés par locuteur (nouveau tour après TURN_GAP_S de silence), puis les tours
    sont triés : un « okay » glissé par B pendant une phrase de D ne coupe pas la phrase de D en deux.
    """
    turns: list[dict] = []
    current: dict[str, dict] = {}
    for w in sorted(words(meeting, manual), key=lambda w: (w["spk"], w["start"])):
        t = current.get(w["spk"])
        if w["punc"]:
            if t is not None:
                t["text"] += w["text"]
            continue
        if t is None or w["start"] - t["end"] > TURN_GAP_S:
            t = {"spk": w["spk"], "start": w["start"], "end": w["end"], "text": w["text"]}
            current[w["spk"]] = t
            turns.append(t)
        else:
            t["text"] += " " + w["text"]
            t["end"] = max(t["end"], w["end"])
    return sorted(turns, key=lambda t: (t["start"], t["end"]))


def reference_speaker_text(meeting: str, manual: Path = AMI_MANUAL_DIR) -> dict[str, str]:
    """Texte de chaque locuteur (pour le cpWER)."""
    out: dict[str, list[str]] = {}
    for w in words(meeting, manual):
        if not w["punc"]:
            out.setdefault(w["spk"], []).append(w["text"])
    return {k: " ".join(v) for k, v in out.items()}


def reference_diarization(meeting: str, gap: float = MERGE_GAP_S, manual: Path = AMI_MANUAL_DIR) -> list[tuple]:
    """Segments (start, end, spk) : mots horodatés de chaque locuteur, fusionnés si l'écart < gap."""
    by_spk: dict[str, list[tuple[float, float]]] = {}
    for w in words(meeting, manual):
        if w["punc"] or not w["timed"] or w["end"] <= w["start"]:
            continue
        by_spk.setdefault(w["spk"], []).append((w["start"], w["end"]))
    segs = []
    for spk, iv in by_spk.items():
        iv.sort()
        s, e = iv[0]
        for a, b in iv[1:]:
            if a - e < gap:
                e = max(e, b)
            else:
                segs.append((s, e, spk))
                s, e = a, b
        segs.append((s, e, spk))
    return sorted(segs)


def speaker_roles(meeting: str, manual: Path = AMI_MANUAL_DIR) -> dict[str, str]:
    """{lettre: rôle} (PM, ID, UI, ME pour les réunions de scénario) depuis meetings.xml."""
    root = ET.parse(manual / "corpusResources" / "meetings.xml").getroot()
    for m in root:
        if m.get("observation") == meeting:
            return {s.get("nxt_agent"): s.get("role") or "" for s in m}
    return {}


def has_summary(meeting: str, manual: Path = AMI_MANUAL_DIR) -> bool:
    return (manual / "abstractive" / f"{meeting}.abssumm.xml").exists()


def summary(meeting: str, manual: Path = AMI_MANUAL_DIR) -> dict[str, list[str]]:
    """Résumé humain : {abstract, decisions, actions, problems} (phrases ; « NA. » retiré)."""
    root = ET.parse(manual / "abstractive" / f"{meeting}.abssumm.xml").getroot()
    out = {"abstract": [], "decisions": [], "actions": [], "problems": []}
    for part in root:
        if part.tag in out:
            for s in part.iter("sentence"):
                txt = " ".join((s.text or "").split())
                if txt and txt.upper().rstrip(".") != "NA":
                    out[part.tag].append(txt)
    return out


def save_references(meetings: list[str], out_dir: Path) -> None:
    """Exporte les références (texte, tours, diarisation, résumé) en JSON lisible."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in meetings:
        ref = {"meeting": m, "roles": speaker_roles(m), "text": reference_text(m), "turns": reference_turns(m),
               "diarization": reference_diarization(m), "summary": summary(m) if has_summary(m) else None}
        (out_dir / f"{m}.json").write_text(json.dumps(ref, ensure_ascii=False, indent=1))
