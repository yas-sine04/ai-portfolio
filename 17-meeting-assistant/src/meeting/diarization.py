"""Diarisation « qui parle quand » sans jeton ni GPU.

1. Détection de parole : Silero VAD (fourni avec faster-whisper, ONNX), réglée sur le dev.
2. Fenêtres glissantes de 1,5 s (pas de 0,75 s) dans les zones de parole.
3. Empreinte vocale de chaque fenêtre : ResNet34 WeSpeaker entraîné sur VoxCeleb (ONNX, CC BY 4.0).
4. Classification ascendante hiérarchique (cosinus, lien moyen) : seuil réglé sur les réunions de dev,
   ou nombre de locuteurs imposé quand on le connaît.
5. Chaque trame de 10 ms prend l'étiquette de la fenêtre dont le centre est le plus proche.

Limite assumée : une seule personne par instant (la parole superposée compte comme manquée).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .config import SR, THREADS, WESPEAKER_ONNX

WIN_S, STEP_S = 1.5, 0.75
MIN_REGION_S = 0.3          # zones de parole plus courtes ignorées
FRAME_S = 0.01


# --------------------------------------------------------------------------- 1. parole
VAD_HOP_S = 512 / SR            # Silero donne une probabilité de parole toutes les 32 ms
# Réglages choisis sur les réunions de dev (voir reports/vad_dev.json) : seuil, silence minimal comblé, marge.
VAD_THRESHOLD, VAD_MIN_SILENCE_S, VAD_PAD_S = 0.4, 1.0, 0.2
VAD_MIN_SPEECH_S = 0.1


def speech_probs(audio: np.ndarray) -> np.ndarray:
    """Probabilité de parole par trame de 32 ms (Silero VAD, modèle ONNX fourni avec faster-whisper)."""
    from faster_whisper.vad import get_vad_model

    n = 512
    padded = np.pad(audio, (0, (n - len(audio) % n) % n))
    return np.asarray(get_vad_model()(padded), dtype=np.float32).reshape(-1)


def regions_from_probs(probs: np.ndarray, threshold: float = VAD_THRESHOLD, min_silence_s: float = VAD_MIN_SILENCE_S,
                       pad_s: float = VAD_PAD_S, min_speech_s: float = VAD_MIN_SPEECH_S,
                       duration_s: float | None = None) -> list[tuple[float, float]]:
    """Zones de parole : hystérésis (entrée ≥ seuil, sortie < seuil − 0,15), silences courts comblés,
    zones trop courtes retirées, puis marge de part et d'autre."""
    neg = max(threshold - 0.15, 0.01)
    regions, start, in_speech = [], 0, False
    for i, p in enumerate(probs):
        if not in_speech and p >= threshold:
            in_speech, start = True, i
        elif in_speech and p < neg:
            in_speech = False
            regions.append([start * VAD_HOP_S, i * VAD_HOP_S])
    if in_speech:
        regions.append([start * VAD_HOP_S, len(probs) * VAD_HOP_S])
    merged: list[list[float]] = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < min_silence_s:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    end = duration_s if duration_s is not None else len(probs) * VAD_HOP_S
    out: list[list[float]] = []
    for a, b in merged:
        if b - a < min_speech_s:
            continue
        a, b = max(0.0, a - pad_s), min(end, b + pad_s)
        if out and a <= out[-1][1]:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in out]


def speech_regions(audio: np.ndarray, **kw) -> list[tuple[float, float]]:
    return regions_from_probs(speech_probs(audio), duration_s=len(audio) / SR, **kw)


# --------------------------------------------------------------------------- 2. fenêtres
def make_windows(regions: list[tuple[float, float]], win: float = WIN_S, step: float = STEP_S) -> np.ndarray:
    """Fenêtres (début, fin) couvrant chaque zone ; une zone courte donne une seule fenêtre."""
    out = []
    for s, e in regions:
        if e - s < MIN_REGION_S:
            continue
        if e - s <= win:
            out.append((s, e))
            continue
        t = s
        while t + win < e:
            out.append((t, t + win))
            t += step
        out.append((max(s, e - win), e))   # dernière fenêtre calée sur la fin de la zone
    return np.array(out, dtype=np.float64).reshape(-1, 2)


# --------------------------------------------------------------------------- 3. empreintes
def fbank(x: np.ndarray) -> np.ndarray:
    """80 bancs de filtres Mel façon Kaldi (25 ms / 10 ms), normalisés par la moyenne (comme WeSpeaker)."""
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.samp_freq = SR
    opts.mel_opts.num_bins = 80
    f = knf.OnlineFbank(opts)
    f.accept_waveform(SR, (x * 32768.0).tolist())
    f.input_finished()
    feats = np.array([f.get_frame(i) for i in range(f.num_frames_ready)], dtype=np.float32)
    return feats - feats.mean(axis=0, keepdims=True)


@lru_cache(maxsize=1)
def _session(threads: int = THREADS):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(WESPEAKER_ONNX), so, providers=["CPUExecutionProvider"])


def embed(audio: np.ndarray, windows: np.ndarray, batch: int = 32) -> np.ndarray:
    """Empreintes L2-normalisées (n, 256). Les fenêtres de même durée sont traitées par lots."""
    sess = _session()
    feats = [fbank(audio[int(s * SR):int(e * SR)]) for s, e in windows]
    out = np.zeros((len(windows), 256), dtype=np.float32)
    by_len: dict[int, list[int]] = {}
    for i, f in enumerate(feats):
        by_len.setdefault(len(f), []).append(i)
    for n, idx in by_len.items():
        if n == 0:
            continue
        for k in range(0, len(idx), batch):
            ii = idx[k:k + batch]
            out[ii] = sess.run(None, {"feats": np.stack([feats[i] for i in ii])})[0]
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.maximum(norms, 1e-8)


# --------------------------------------------------------------------------- 4. regroupement
def cluster(emb: np.ndarray, threshold: float | None = 0.7, n_speakers: int | None = None,
            min_cluster_frac: float = 0.0) -> np.ndarray:
    """Étiquettes par fenêtre. threshold = distance cosinus maximale pour fusionner deux groupes.

    min_cluster_frac : les groupes plus petits que cette fraction des fenêtres sont rattachés au groupe
    le plus proche (centroïde), ce qui évite les « locuteurs » faits de quelques fenêtres bruitées.

    Nombre de locuteurs imposé : k-moyennes sur les empreintes normalisées (distance cosinus). Choisi sur
    le dev : avec la liaison moyenne, quelques fenêtres bruitées formaient leurs propres groupes et
    plusieurs vrais locuteurs étaient fusionnés (DER 28,7 % contre 13,6 %, voir README).
    """
    from sklearn.cluster import AgglomerativeClustering, KMeans

    if len(emb) < 2:
        return np.zeros(len(emb), dtype=int)
    if n_speakers is not None:
        k = min(n_speakers, len(emb))
        x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        labels = KMeans(k, n_init=10, random_state=0).fit_predict(x)
        _, labels = np.unique(labels, return_inverse=True)
        return labels
    model = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold, metric="cosine",
                                    linkage="average")
    labels = model.fit_predict(emb)
    if min_cluster_frac > 0:
        counts = np.bincount(labels)
        big = np.where(counts >= min_cluster_frac * len(emb))[0]
        if 0 < len(big) < len(counts):
            cent = np.stack([emb[labels == c].mean(0) for c in big])
            cent /= np.linalg.norm(cent, axis=1, keepdims=True)
            small = ~np.isin(labels, big)
            labels[small] = big[np.argmax(emb[small] @ cent.T, axis=1)]
    _, labels = np.unique(labels, return_inverse=True)   # étiquettes 0..k-1
    return labels


# --------------------------------------------------------------------------- 5. segments
def to_segments(windows: np.ndarray, labels: np.ndarray, regions: list[tuple[float, float]]) -> list[tuple]:
    """Segments (début, fin, « SPK_i ») : chaque trame de parole prend l'étiquette de la fenêtre la plus centrée."""
    if len(windows) == 0:
        return []
    centers = windows.mean(axis=1)
    order = np.argsort(centers)
    centers, labels = centers[order], labels[order]
    segs: list[list] = []
    for s, e in regions:
        if e - s < MIN_REGION_S:
            continue
        t = np.arange(s + FRAME_S / 2, e, FRAME_S)
        j = np.clip(np.searchsorted(centers, t), 1, len(centers) - 1)
        nearest = np.where(np.abs(centers[j - 1] - t) <= np.abs(centers[j] - t), j - 1, j)
        lab = labels[nearest]
        cuts = np.flatnonzero(np.diff(lab)) + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(lab)]):
            seg = [round(s + a * FRAME_S, 2), round(min(e, s + b * FRAME_S), 2), f"SPK_{lab[a]}"]
            if segs and segs[-1][2] == seg[2] and seg[0] - segs[-1][1] < 0.05:
                segs[-1][1] = seg[1]
            else:
                segs.append(seg)
    return [tuple(x) for x in segs]


@dataclass
class DiarizationFeatures:
    """Tout ce qui précède le regroupement : se calcule une fois, se met en cache, se re-regroupe à volonté."""
    regions: list[tuple[float, float]]
    windows: np.ndarray
    emb: np.ndarray

    def save(self, path) -> None:
        np.savez_compressed(path, regions=np.array(self.regions).reshape(-1, 2), windows=self.windows, emb=self.emb)

    @classmethod
    def load(cls, path) -> "DiarizationFeatures":
        d = np.load(path)
        return cls([tuple(r) for r in d["regions"]], d["windows"], d["emb"])


def features(audio: np.ndarray, probs: np.ndarray | None = None) -> DiarizationFeatures:
    probs = speech_probs(audio) if probs is None else probs
    regions = regions_from_probs(probs, duration_s=len(audio) / SR)
    windows = make_windows(regions)
    return DiarizationFeatures(regions, windows, embed(audio, windows))


def diarize(audio: np.ndarray | None = None, feats: DiarizationFeatures | None = None,
            threshold: float = 0.7, n_speakers: int | None = None, min_cluster_frac: float = 0.0) -> list[tuple]:
    feats = feats or features(audio)
    labels = cluster(feats.emb, threshold, n_speakers, min_cluster_frac)
    return to_segments(feats.windows, labels, feats.regions)


def single_speaker(feats: DiarizationFeatures) -> list[tuple]:
    """Référence naïve : toute la parole détectée attribuée à une seule personne."""
    return [(round(s, 2), round(e, 2), "SPK_0") for s, e in feats.regions if e - s >= MIN_REGION_S]
