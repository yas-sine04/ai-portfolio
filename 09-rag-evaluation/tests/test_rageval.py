import json

import pytest
from rag.llm import FakeLLM

from rageval import judge
from rageval.annotate import sample_for_annotation
from rageval.metrics import cohen_kappa, confusion, context_precision, context_recall
from rageval.systems import SpanRetrieverAdapter, parse_spec

GOLD = {"doc_id": "d1", "start": 100, "end": 200}


def ctx(doc, s, e):
    return {"doc_id": doc, "start": s, "end": e, "title": "T", "text": "x"}


def test_context_precision_rewards_early_relevant_passages():
    good, bad = ctx("d1", 90, 210), ctx("d2", 0, 500)
    assert context_precision([good, bad, bad, bad], GOLD) == 1.0
    assert context_precision([bad, good, bad, bad], GOLD) == 0.5
    assert context_precision([bad] * 4, GOLD) == 0.0
    # un passage qui ne couvre qu'un tiers de la référence n'est pas pertinent
    assert context_precision([ctx("d1", 0, 133)], GOLD) == 0.0


def test_context_recall_is_union_coverage():
    assert context_recall([ctx("d1", 100, 150), ctx("d1", 150, 200)], GOLD) == 1.0
    assert context_recall([ctx("d1", 100, 150), ctx("d2", 150, 200)], GOLD) == 0.5


def test_kappa_and_confusion():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    assert confusion(["a", "b"], ["a", "a"], ["a", "b"]).tolist() == [[1, 0], [1, 0]]


def test_split_claims_removes_citations_and_short_fragments():
    claims = judge.split_claims("Le délai est de 15 jours [1][2]. Oui.\n- Il est prorogé au jour ouvrable suivant [3].")
    assert claims == ["Le délai est de 15 jours.", "Il est prorogé au jour ouvrable suivant."]


def test_faithfulness_parsing_and_retry():
    contexts = [ctx("d1", 0, 10)]
    llm = FakeLLM('{"verdicts": [{"n": 1, "soutenue": true}, {"n": 2, "soutenue": false}]}')
    r = judge.judge_faithfulness(llm, "Première affirmation longue. Deuxième affirmation longue.", contexts)
    assert r["supported"] == [True, False] and r["faithfulness"] == 0.5
    bad = FakeLLM("pas du json")
    r = judge.judge_faithfulness(bad, "Une affirmation assez longue.", contexts)
    assert r["faithfulness"] is None and len(bad.calls) == 2  # une nouvelle tentative, puis abandon


def test_correctness_and_refusal_are_handled():
    llm = FakeLLM('{"verdict": "partiel", "pertinence": "oui", "justification": "incomplet"}')
    assert judge.judge_correctness(llm, "Q ?", "R", "A")["verdict"] == "partiel"
    row = {"system": "s", "qid": "q1", "question": "Q ?", "reference": "R", "contexts": [],
           "answer": "Je ne sais pas : les documents disponibles ne couvrent pas cette question."}
    j = judge.judge_row(FakeLLM(), row)
    assert j["verdict"] == "refus" and j["faithfulness"] is None


def test_annotation_sample_is_balanced_and_skips_refusals():
    rows = [{"system": s, "qid": f"q{i}", "answer": "Réponse [1]." if i % 5 else "Je ne sais pas."}
            for s in ("A", "B") for i in range(30)]
    sample = sample_for_annotation(rows, n=20, seed=0)
    assert len(sample) == 20 and sum(r["system"] == "A" for r in sample) == 10
    assert all("Je ne sais pas" not in r["answer"] for r in sample)
    assert sample == sample_for_annotation(rows, n=20, seed=0)


def test_adapter_exposes_spans_with_positions():
    from advrag.chunkers import Span

    class R:
        spans = [Span("d1", "T", "u", 0, 10, "abc"), Span("d1", "T", "u", 10, 20, "def")]

        def search(self, q, k):
            return [(1, 0.9), (0, 0.5)][:k]

    a = SpanRetrieverAdapter(R())
    hits = a.retrieve("q", 2)
    assert [c.text for c, _ in hits] == ["def", "abc"] and hits[0][0].metadata == {"start": 10, "end": 20}
    assert a.last[0].start == 10
    assert parse_spec("by_heading | hybrid+bge-reranker-m3") == ("by_heading", "hybrid+bge-reranker-m3")


def test_split_claims_keeps_code_article_references_together():
    claims = judge.split_claims("Voir les articles L. 3341-7 et R. 3341-6 du Code du travail [2]. "
                                "Selon l'art. 5 du décret, le délai court. Le PEE est bloqué 5 ans.")
    assert claims == ["Voir les articles L. 3341-7 et R. 3341-6 du Code du travail.",
                      "Selon l'art. 5 du décret, le délai court.", "Le PEE est bloqué 5 ans."]
