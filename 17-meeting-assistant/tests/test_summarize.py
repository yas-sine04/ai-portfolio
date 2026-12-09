import json

from meeting import baselines, summarize as S


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def json(self, prompt, schema, max_tokens=900):
        self.prompts.append(prompt)
        if "points" in schema["properties"]:
            return {"points": [f"point {len(self.prompts)}"], "decisions": [], "actions": ["A will do X"],
                    "problems": "budget"}, {"prompt_tokens": 10, "completion_tokens": 5}
        return {"summary": "The  team met.", "decisions": ["Use rubber"], "actions": ["A will do X"],
                "problems": []}, {"prompt_tokens": 20, "completion_tokens": 8}


def lines(n, words=100):
    return "\n".join(f"Locuteur A : " + " ".join(["mot"] * words) for _ in range(n))


def test_chunk_lines_never_splits_a_line():
    ch = S.chunk_lines(lines(10).splitlines(), max_words=250)
    assert len(ch) == 5 and all(len(c.splitlines()) == 2 for c in ch)


def test_map_reduce_calls_and_report():
    llm = FakeLLM()
    rep = S.summarize(lines(60), llm=llm, max_words=2500)      # 6 180 mots → 3 blocs + 1 synthèse
    assert rep.llm_calls == 4 and len(rep.notes) == 3
    assert rep.notes[0]["problems"] == ["budget"]              # chaîne isolée → liste
    assert "[actions] A will do X" in llm.prompts[-1] and "Part 3:" in llm.prompts[-1]
    assert rep.summary == "The team met." and rep.prompt_tokens == 3 * 10 + 20
    md = rep.markdown()
    assert "## Décisions" in md and "- Use rubber" in md and "_Aucun(e)._" in md


def test_short_meeting_single_call_and_truncate():
    llm = FakeLLM()
    assert S.summarize(lines(3), llm=llm).llm_calls == 1
    llm = FakeLLM()
    rep = S.summarize(lines(80), llm=llm, strategy="truncate")
    assert rep.llm_calls == 1 and len(llm.prompts[0].split()) < S.TRUNCATE_WORDS * 1.4


def test_parse_json_tolerates_fences():
    assert S.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert S.parse_json("rien") == {}
    r = S.Report.from_dict(json.loads(json.dumps(S.Report(summary="x").to_dict())))
    assert r.summary == "x"


def test_baselines_respect_budget_and_order():
    turns = [{"text": "ok"}, {"text": "we need a remote control that is cheap and trendy"},
             {"text": "the remote control budget is twelve euros fifty per unit"},
             {"text": "yeah"}, {"text": "the remote control should glow in the dark for users"}]
    lead = baselines.lead(turns, 12)
    assert len(lead.split()) == 12 and lead.startswith("we need")
    tr = baselines.textrank(turns, 15)
    assert len(tr.split()) <= 15 + 0 and len(tr.split()) == 15
    order = [t["text"] for t in turns if t["text"].split()[0] in {x.split()[0] for x in tr.splitlines()}]
    assert tr.splitlines()[0].split()[:2] == order[0].split()[:2]


def test_reuse_notes_only_reruns_reduce():
    llm = FakeLLM()
    notes = [{"points": ["p1"], "decisions": [], "actions": [], "problems": []},
             {"points": ["p2"], "decisions": ["d"], "actions": [], "problems": []}]
    rep = S.summarize(lines(60), llm=llm, notes=notes)
    assert rep.llm_calls == 1 and rep.notes == notes and "[decisions] d" in llm.prompts[0]


class _Resp:
    def __init__(self, content, finish):
        self.status_code = 200
        self._d = {"choices": [{"message": {"content": content}, "finish_reason": finish}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 7}}

    def raise_for_status(self):
        pass

    def json(self):
        return self._d


class _HTTP:
    def __init__(self):
        self.max_tokens = []

    def post(self, url, json):
        self.max_tokens.append(json["max_tokens"])
        if len(self.max_tokens) == 1:
            return _Resp('{"summary": "coup', "length")            # JSON coupé par max_tokens
        return _Resp('{"summary": "ok", "decisions": [], "actions": [], "problems": []}', "stop")


def test_truncated_json_is_retried_with_bigger_budget():
    llm = S.LLM()
    llm.http = _HTTP()
    out, usage = llm.json("p", S.REPORT_SCHEMA, max_tokens=900)
    assert out["summary"] == "ok" and llm.http.max_tokens == [900, 1800]
    assert usage["truncated"] == 1 and usage["calls"] == 2 and usage["completion_tokens"] == 14


def test_cached_llm_replays_calls_and_their_latency(tmp_path):
    from meeting.eval_summary import CachedLLM

    class OK(_HTTP):
        def post(self, url, json):
            self.max_tokens.append(json["max_tokens"])
            return _Resp('{"summary": "ok", "decisions": [], "actions": [], "problems": []}', "stop")

    llm = CachedLLM(cache_dir=tmp_path)
    llm.http = OK()
    a = llm.json("p", S.REPORT_SCHEMA)
    b = llm.json("p", S.REPORT_SCHEMA)
    assert a == b and len(llm.http.max_tokens) == 1 and llm.replayed_s >= 0.0
    llm.json("autre consigne", S.REPORT_SCHEMA)
    assert len(llm.http.max_tokens) == 2
