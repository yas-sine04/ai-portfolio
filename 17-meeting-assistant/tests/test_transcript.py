from meeting import transcript as T


def W(s, e, txt):
    return {"start": s, "end": e, "text": txt}


def test_assign_by_overlap_snap_and_previous():
    segs = [(0.0, 2.0, "SPK_1"), (2.0, 4.0, "SPK_0"), (10.0, 12.0, "SPK_1")]
    words = [W(0.5, 0.9, "a"), W(1.9, 2.4, "b"),     # recouvre surtout SPK_0
             W(4.3, 4.5, "c"),                       # hors segment, à 0,3 s de SPK_0 : rattaché
             W(7.0, 7.2, "d")]                       # loin de tout : locuteur précédent
    out = T.assign_speakers(words, segs)
    assert [w["spk"] for w in out] == ["SPK_1", "SPK_0", "SPK_0", "SPK_0"]


def test_turns_rename_render():
    words = [{**W(0, 1, "hello"), "spk": "SPK_3"}, {**W(1.1, 1.5, "all"), "spk": "SPK_3"},
             {**W(2, 3, "hi"), "spk": "SPK_0"}, {**W(5, 6, "so"), "spk": "SPK_0"}]
    turns = T.to_turns(words, gap_s=1.0)
    assert [t["text"] for t in turns] == ["hello all", "hi", "so"]     # nouveau tour après 2 s de silence
    named, names = T.rename_speakers(turns)
    assert names == {"SPK_3": "Locuteur A", "SPK_0": "Locuteur B"}
    assert T.render(named).splitlines()[0] == "[00:00:00] Locuteur A : hello all"
    assert T.fmt_time(3725) == "01:02:05"
    assert T.speaker_text(words) == {"SPK_3": "hello all", "SPK_0": "hi so"}


def test_assign_speakers_long_segment_with_many_interjections():
    # un long tour de A, entrecoupé de 20 courtes interjections de B : un mot de A après elles doit rester à A
    segs = [(0.0, 100.0, "A")] + [(1.0 + 2 * k, 1.5 + 2 * k, "B") for k in range(20)]
    out = T.assign_speakers([W(60.0, 60.4, "x")], segs)
    assert out[0]["spk"] == "A"
