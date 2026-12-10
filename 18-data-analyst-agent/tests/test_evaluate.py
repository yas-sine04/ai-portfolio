from analyst import evaluate as E


def test_same_result_is_order_and_duplicate_insensitive():
    assert E.same_result([(1, "a"), (2, "b")], [(2, "b"), (1, "a"), (1, "a")])
    assert not E.same_result([(1,)], [(1,), (2,)])
    assert not E.same_result([(1.0000001,)], [(1.0,)])


def test_wilson_and_mcnemar():
    lo, hi = E.wilson(40, 100)
    assert 0.30 < lo < 0.40 < hi < 0.50
    m = E.mcnemar([True] * 10 + [False] * 5, [False] * 10 + [True] * 5)
    assert m["seul_premier"] == 10 and m["seul_second"] == 5 and 0.2 < m["p"] < 0.4


def test_chart_choice():
    from analyst import chart
    assert chart.choose(["n"], [(42,)]).kind == "kpi"
    assert chart.choose(["year", "races"], [(2001, 17), (2002, 17), (2003, 16)]).kind == "line"
    s = chart.choose(["month", "amount"], [("2024-01", 3.0), ("2024-02", 5.0), ("2024-03", 4.0)])
    assert (s.kind, s.x, s.y) == ("line", 0, 1)
    s = chart.choose(["city", "customers"], [("Paris", 2), ("Lyon", 1)])
    assert (s.kind, s.x, s.y) == ("bar", 0, 1)
    assert chart.choose(["name", "city"], [("a", "b"), ("c", "d")]).kind == "table"
    assert chart.choose(["city", "n"], [(f"c{i}", i) for i in range(40)]).kind == "table"
    assert chart.choose(["x"], []).kind == "empty"
    png = chart.render_png(["city", "customers"], [("Paris", 2), ("Lyon", 1)], chart.ChartSpec("bar", 0, 1))
    assert png and png.startswith("iVBOR")          # signature PNG en base64


def _fake_bird(tmp_path, monkeypatch, n_per=(("a", "simple", 30), ("a", "challenging", 50), ("b", "moderate", 20))):
    import json
    lines, qid = [], 0
    for dbid, diff, n in n_per:
        for _ in range(n):
            lines.append(json.dumps({"question_id": qid, "db_id": dbid, "difficulty": diff}))
            qid += 1
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(lines))
    monkeypatch.setattr(E, "BIRD_QUESTIONS", qfile)
    monkeypatch.setattr(E, "SPLIT", tmp_path / "split.json")
    return qid


def test_test_subset_is_stratified_disjoint_and_reproducible(tmp_path, monkeypatch):
    import json
    _fake_bird(tmp_path, monkeypatch)
    monkeypatch.setattr(E, "N_DEV", 20)
    split = E.make_split()
    sub = E.make_test_subset(n=40)
    assert len(sub) == 40 and set(sub) <= set(split["test"]) and not set(sub) & set(split["dev"])
    qs = E.questions()
    from collections import Counter
    c = Counter((qs[i]["db_id"], qs[i]["difficulty"]) for i in sub)
    full = Counter((qs[i]["db_id"], qs[i]["difficulty"]) for i in split["test"])
    for k in full:                                    # proportionnel à une unité près
        assert abs(c[k] - 40 * full[k] / len(split["test"])) < 1
    assert E.make_test_subset(n=40) == sub
    assert json.loads((tmp_path / "split.json").read_text())["test_eval"] == sub


def test_derive_first_attempt_scores_the_first_query(tmp_path, monkeypatch, shop_db):
    import json
    _fake_bird(tmp_path, monkeypatch, n_per=(("shop", "simple", 2),))
    monkeypatch.setattr(E, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(E, "db_path", lambda dbid: shop_db)
    gold = {0: "SELECT name FROM customer WHERE city = 'Paris'", 1: "SELECT COUNT(*) FROM customer"}
    monkeypatch.setattr(E, "gold_rows", lambda q, con: con.execute(gold[q["question_id"]]).fetchall())
    src = tmp_path / "runs" / "dev" / "agent"
    src.mkdir(parents=True)
    # Q0 : 1er essai faux (Lyon), corrigé au 2e ; Q1 : juste du premier coup.
    recs = {0: {"trace": [{"sql": "SELECT name FROM customer WHERE city = 'Lyon'", "error": ""},
                          {"sql": gold[0], "error": ""}], "llm_calls": 2},
            1: {"trace": [{"sql": gold[1], "error": ""}], "llm_calls": 1}}
    for qid, r in recs.items():
        r.update({"question_id": qid, "values": [], "prompt_tokens": 10, "completion_tokens": 5,
                  "latency_s": 3.0, "correct": True})
        (src / f"{qid}.json").write_text(json.dumps(r))
    E.derive_first_attempt("dev")
    out = {i: json.loads((tmp_path / "runs" / "dev" / "agent_sans_correction" / f"{i}.json").read_text())
           for i in recs}
    assert not out[0]["correct"] and out[0]["latency_s"] is None
    assert out[1]["correct"] and out[1]["latency_s"] == 3.0
