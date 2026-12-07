import numpy as np
import pytest

from advrag.chunkers import STRATEGIES, Span, _pack, is_heading, merge_small_sections
from advrag.metrics import bootstrap_ci, context_recall, is_relevant, paired_bootstrap_diff, query_metrics
from advrag.questions import lexical_overlap, parse_json, pick_passage
from advrag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever, rrf, tokenize
from rag.corpus import Document

TEXT = ("Introduction générale de la fiche sur les congés.\n"
        "Quelle est la durée des congés ?\n"
        "Le salarié acquiert 2,5 jours ouvrables par mois. " * 8 + "\n"
        "Le report des congés\n"
        "Les congés non pris peuvent être reportés sous conditions. " * 6)
DOC = Document("d1", "Les congés payés", "https://ex.fr", "2025", TEXT)


@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_spans_point_to_real_text_and_cover_document(strategy):
    spans = STRATEGIES[strategy](DOC, 200, 40)
    assert all(0 <= s.start < s.end <= len(TEXT) for s in spans)
    assert all(s.end - s.start <= 200 for s in spans)
    assert all(TEXT[s.start:s.end].strip() in s.text for s in spans)        # le texte indexé = le texte pointé
    covered = np.zeros(len(TEXT), bool)
    for s in spans:
        covered[s.start:s.end] = True
    non_space = np.array([not c.isspace() for c in TEXT])
    assert covered[non_space].all()                                         # aucun caractère perdu


def test_pack_overlap_and_progress():
    units = [(i * 10, i * 10 + 9) for i in range(30)]
    spans = _pack(units, size=50, overlap=20)
    assert spans[0] == (0, 49)
    assert all(b[0] < a[1] for a, b in zip(spans, spans[1:]))               # recouvrement
    assert all(b[0] > a[0] for a, b in zip(spans, spans[1:]))               # progression
    assert spans[-1][1] == 299


def test_heading_detection_and_prefix():
    assert is_heading("Quelle est la durée des congés ?")
    assert is_heading("Le report des congés")
    assert not is_heading("Le salarié acquiert 2,5 jours ouvrables par mois.")
    spans = STRATEGIES["by_heading"](DOC, 200, 40)
    report = [s for s in spans if s.section == "Le report des congés"]
    assert report and all(s.text.startswith("Le report des congés") for s in report)


def test_tokenize():
    assert tokenize("Les congés payés des salariés") == ["conge", "paye", "salarie"]


def test_rrf_rewards_agreement():
    fused = rrf([[(1, 9.0), (2, 8.0), (3, 7.0)], [(3, 0.9), (1, 0.8), (4, 0.1)]], k=60)
    assert fused[0][0] == 1 and {i for i, _ in fused} == {1, 2, 3, 4}


class TinyEmbedder:
    model_name = "tiny"

    def embed_passages(self, texts, **_):
        return np.array([[t.count("congé"), t.count("nuit"), 1.0] for t in texts], np.float32)

    def embed_query(self, t):
        return np.array([t.count("congé"), t.count("nuit"), 1.0], np.float32)


def test_hybrid_retriever_end_to_end():
    docs = [DOC, Document("d2", "Le travail de nuit", "u", "", "Le travail de nuit ouvre droit à du repos. " * 5)]
    spans = [s for d in docs for s in STRATEGIES["recursive"](d, 200, 40)]
    hyb = HybridRetriever(BM25Retriever(spans), DenseRetriever(spans, TinyEmbedder()), depth=10)
    top = hyb.search("travail de nuit repos", 3)
    assert spans[top[0][0]].doc_id == "d2"


def test_retrieval_metrics():
    q = {"doc_id": "d", "start": 100, "end": 200}
    good, half, other = Span("d", "", "", 90, 210, ""), Span("d", "", "", 150, 400, ""), Span("x", "", "", 0, 999, "")
    assert is_relevant(good, q) and is_relevant(half, q) and not is_relevant(other, q)
    assert context_recall([half], q) == pytest.approx(0.5)
    m = query_metrics([other, half, good], q)
    assert m["mrr"] == 0.5 and m["hit@1"] == 0 and m["hit@3"] == 1 and m["doc_hit@1"] == 0


def test_bootstrap():
    lo, hi = bootstrap_ci([0, 1] * 50)
    assert lo < 0.5 < hi
    d, lo, hi, p = paired_bootstrap_diff([1] * 30, [0] * 30)
    assert d == 1 and lo == 1 and p == 0


def test_question_helpers():
    assert parse_json('Voici : {"question": "Quoi ?", "answer": "Ça."}') == {"question": "Quoi ?", "answer": "Ça."}
    assert parse_json("pas de json") is None
    assert lexical_overlap("congés payés salarié", "le salarié a des congés") == pytest.approx(2 / 3)
    import random
    s, e = pick_passage(TEXT, random.Random(0), 100, 500)
    assert 100 <= e - s <= 500


def test_small_sections_are_merged():
    secs = [(0, 50, "Titre A"), (50, 60, "Faux titre"), (60, 500, "Titre B"), (500, 520, "Fin")]
    merged = merge_small_sections(secs, min_chars=100)
    assert len(merged) == 1 and merged[0][:2] == (0, 520) and merged[0][2].startswith("Titre A · Faux titre")
    assert merged[-1][1] == 520 and all(e - s >= 100 for s, e, _ in merged)


def test_dev_test_split_is_disjoint_and_deterministic():
    from advrag.benchmark import split_dev_test
    ids = [f"q{i:03d}" for i in range(11)]
    dev, test = split_dev_test(ids)
    assert dev.isdisjoint(test) and dev | test == set(ids) and len(dev) == 5
    assert split_dev_test(list(reversed(ids))) == (dev, test)
