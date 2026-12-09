import numpy as np
import soundfile as sf

from meeting import asr, cli, diarization, pipeline


class FakeLLM:
    def json(self, prompt, schema, max_tokens=900):
        return {"summary": "On a parlé du budget.", "decisions": ["Budget validé"], "actions": [],
                "problems": []}, {}


def fake_transcribe(audio, model, language=None, **kw):
    t = asr.Transcript(language="fr", duration_s=len(audio) / 16000)
    t.words = [{"start": 0.1, "end": 0.5, "text": "Bonjour"}, {"start": 0.6, "end": 1.0, "text": "à tous."},
               {"start": 2.1, "end": 2.6, "text": "Merci."}]
    t.segments = [{"start": 0.1, "end": 2.6, "text": "Bonjour à tous. Merci."}]
    return t


def fake_diarize(audio=None, feats=None, threshold=0.7, n_speakers=None, min_cluster_frac=0.0):
    return [(0.0, 1.5, "SPK_2"), (2.0, 3.0, "SPK_0")]


def test_process_end_to_end(monkeypatch):
    monkeypatch.setattr(asr, "transcribe", fake_transcribe)
    monkeypatch.setattr(diarization, "diarize", fake_diarize)
    steps = []
    res = pipeline.process(np.zeros(16000 * 3, dtype=np.float32), llm=FakeLLM(),
                           progress=lambda f, m: steps.append(f))
    assert [t["spk"] for t in res.turns] == ["Locuteur A", "Locuteur B"]
    assert res.transcript_text.splitlines()[0] == "[00:00:00] Locuteur A : Bonjour à tous."
    assert res.report.decisions == ["Budget validé"] and steps[-1] == 1.0
    assert set(res.timings) == {"transcription_s", "diarisation_s", "resume_s"}


def test_cli_writes_markdown(monkeypatch, tmp_path):
    monkeypatch.setattr(asr, "transcribe", fake_transcribe)
    monkeypatch.setattr(diarization, "diarize", fake_diarize)
    wav = tmp_path / "r.wav"
    sf.write(wav, np.zeros(16000 * 3, dtype=np.float32), 16000)
    assert cli.main([str(wav), "--sans-resume", "--json"]) == 0
    md = (tmp_path / "r.md").read_text()
    assert "Locuteur B : Merci." in md and (tmp_path / "r.json").exists()
    assert cli.main([str(tmp_path / "absent.wav")]) == 2
