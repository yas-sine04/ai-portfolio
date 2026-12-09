from meeting import ami

M = "XX0001a"


def test_words_sorted_with_untimed_word(manual):
    ws = ami.words(M, manual)
    assert [w["text"] for w in ws][:4] == ["Hello", ",", "everyone", "Yeah"]
    untimed = [w for w in ws if not w["timed"]]
    assert [w["text"] for w in untimed] == ["is"] and untimed[0]["start"] == 4.0   # reprend la fin du mot précédent


def test_reference_text_excludes_punctuation_and_windows(manual):
    assert ami.reference_text(M, manual=manual) == "Hello everyone Yeah Let's start The budget is tight Okay"
    assert ami.reference_text(M, 0.0, 2.0, manual) == "Hello everyone Yeah Let's start"


def test_turns_are_grouped_per_speaker_then_sorted(manual):
    turns = ami.reference_turns(M, manual)
    # le « Yeah » de B pendant la phrase de A ne coupe pas la phrase de A
    assert turns[0] == {"spk": "A", "start": 0.0, "end": 2.0, "text": "Hello, everyone. Let's start"}
    assert turns[1]["spk"] == "B" and turns[1]["text"] == "Yeah"
    assert [t["text"] for t in turns[2:]] == ["The budget is tight", "Okay"]


def test_diarization_merges_short_gaps(manual):
    d = ami.reference_diarization(M, gap=0.5, manual=manual)
    assert (0.0, 2.0, "A") in d and (6.0, 6.5, "A") in d
    assert (3.0, 4.6, "B") in d          # le mot sans horodatage est ignoré, l'écart de 0,2 s fusionné
    assert d == sorted(d)


def test_speaker_text_and_roles(manual):
    assert ami.reference_speaker_text(M, manual)["B"] == "Yeah The budget is tight"
    assert ami.speaker_roles(M, manual) == {"A": "PM", "B": "ID"}


def test_summary_parsing(manual):
    s = ami.summary(M, manual)
    assert s["abstract"] == ["The group met.", "They talked budget."]
    assert s["decisions"] == []           # « NA. » retiré
    assert s["actions"] == ["B will check the budget."]
    assert ami.has_summary(M, manual) and not ami.has_summary("XX0001b", manual)


def test_load_audio_decodes_m4a_with_pyav(tmp_path):
    """libsndfile ne lit pas l'AAC : le repli PyAV doit rendre du mono 16 kHz de la bonne durée."""
    import av
    import numpy as np

    from meeting.ami import SR, load_audio

    p = tmp_path / "bip.m4a"
    sr, n = 44100, 44100 * 2
    t = np.arange(n) / sr
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    with av.open(str(p), "w") as c:
        s = c.add_stream("aac", rate=sr, layout="stereo")
        fr = av.AudioFrame.from_ndarray(np.stack([x, x]), format="fltp", layout="stereo")
        fr.sample_rate = sr
        for pkt in s.encode(fr):
            c.mux(pkt)
        for pkt in s.encode(None):
            c.mux(pkt)
    y = load_audio(p)
    assert y.dtype == np.float32 and y.ndim == 1
    assert abs(len(y) - 2 * SR) < 0.1 * SR
    assert 0.15 < np.abs(y[SR // 2: SR]).max() < 0.45
