import numpy as np
import pytest

from meeting import diarization as D
from meeting.config import WESPEAKER_ONNX


def test_windows_cover_regions():
    w = D.make_windows([(0.0, 0.2), (1.0, 2.0), (3.0, 6.0)])
    assert tuple(w[0]) == (1.0, 2.0)                       # zone courte : une fenêtre ; zone < 0,3 s ignorée
    assert w[-1][1] == 6.0 and np.allclose(w[1:, 1] - w[1:, 0], D.WIN_S)
    assert w[1][0] == 3.0


def test_cluster_threshold_oracle_and_small_cluster_merge():
    rng = np.random.default_rng(0)
    a, b = np.eye(8)[0], np.eye(8)[1]
    emb = np.vstack([a + 0.05 * rng.normal(size=(20, 8)), b + 0.05 * rng.normal(size=(20, 8)),
                     (a + b) / 2 + 0.02 * rng.normal(size=(1, 8))])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    lab = D.cluster(emb, threshold=0.2)
    assert len(set(lab[:20])) == 1 and len(set(lab[20:40])) == 1 and lab[0] != lab[20]
    assert len(set(D.cluster(emb, n_speakers=2))) == 2
    merged = D.cluster(emb, threshold=0.2, min_cluster_frac=0.1)
    assert len(set(merged)) == 2


def test_to_segments_assigns_frames_to_nearest_window():
    windows = np.array([[0.0, 1.5], [0.75, 2.25], [1.5, 3.0]])
    labels = np.array([0, 0, 1])
    segs = D.to_segments(windows, labels, [(0.0, 3.0)])
    assert segs[0][2] == "SPK_0" and segs[-1][2] == "SPK_1"
    assert segs[0][0] == 0.0 and segs[-1][1] == 3.0 and len(segs) == 2
    assert D.single_speaker(D.DiarizationFeatures([(0.0, 3.0), (4.0, 4.1)], windows, np.zeros((3, 2)))) == \
        [(0.0, 3.0, "SPK_0")]


def test_fbank_shape():
    f = D.fbank(np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32))
    assert f.shape == (98, 80) and np.allclose(f.mean(0), 0, atol=1e-4)


@pytest.mark.skipif(not WESPEAKER_ONNX.exists(), reason="modèle WeSpeaker absent")
def test_embeddings_are_normalized(tmp_path):
    x = np.random.default_rng(0).normal(0, 0.1, 16000 * 4).astype(np.float32)
    e = D.embed(x, np.array([[0.0, 1.5], [1.5, 3.0], [3.0, 3.8]]))
    assert e.shape == (3, 256) and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-5)
    f = D.DiarizationFeatures([(0.0, 4.0)], np.array([[0.0, 1.5]]), e[:1])
    f.save(tmp_path / "f.npz")
    g = D.DiarizationFeatures.load(tmp_path / "f.npz")
    assert g.regions == [(0.0, 4.0)] and np.allclose(g.emb, e[:1])


def test_regions_from_probs_hysteresis_fill_pad():
    hop = D.VAD_HOP_S
    p = np.zeros(200, dtype=np.float32)
    p[10:40] = 0.9          # parole
    p[40:44] = 0.4          # entre seuil bas (0,35) et seuil haut : la parole continue (hystérésis)
    p[50:60] = 0.9          # reprise après 6 trames (0,19 s) de silence : comblée si min_silence > 0,19 s
    p[100:102] = 0.9        # 64 ms : trop court, retiré
    r = D.regions_from_probs(p, threshold=0.5, min_silence_s=0.3, pad_s=0.0, min_speech_s=0.1)
    assert r == [(round(10 * hop, 3), round(60 * hop, 3))]
    r = D.regions_from_probs(p, threshold=0.5, min_silence_s=0.1, pad_s=0.0, min_speech_s=0.1)
    assert len(r) == 2 and r[0][1] == round(44 * hop, 3)
    r = D.regions_from_probs(p, threshold=0.5, min_silence_s=0.3, pad_s=0.5, min_speech_s=0.1, duration_s=6.4)
    assert r[0][0] == 0.0
