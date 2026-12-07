import re

import pandas as pd
import pytest

from rag.chunking import chunk_documents, recursive_split
from rag.corpus import rebuild_documents, restore_paragraphs


def test_restore_paragraphs():
    assert restore_paragraphs("légitimes ?Les cas") == "légitimes ?\nLes cas"
    assert restore_paragraphs("le salarié.Il peut") == "le salarié.\nIl peut"
    assert restore_paragraphs("Le burn-outLe burn-out") == "Le burn-out\nLe burn-out"
    assert restore_paragraphs("un CDD de 18 mois") == "un CDD de 18 mois"      # sigles intacts
    assert restore_paragraphs("art.  L. 1221-19") == "art. L. 1221-19"


def test_rebuild_documents_orders_windows_and_keeps_intro():
    df = pd.DataFrame({
        "doc_id": ["a", "a", "a"], "chunk_index": [2, 0, 1], "title": ["T"] * 3, "url": ["u"] * 3,
        "date": ["d"] * 3, "introduction": ["Intro de la fiche."] * 3,
        "text": ["fin du texte.", "Début du", "milieu du"],
    })
    [doc] = rebuild_documents(df)
    assert doc.text == "Intro de la fiche.\nDébut du milieu du fin du texte."


@pytest.mark.parametrize("size,overlap", [(200, 30), (500, 0), (80, 20)])
def test_recursive_split_respects_size_and_loses_nothing(size, overlap):
    text = ("Première phrase du paragraphe. " * 6 + "\n" + "Un mot " * 40 + "\nDernière ligne unique.")
    chunks = recursive_split(text, size, overlap)
    assert all(len(c) <= size for c in chunks)
    joined = " ".join(chunks)
    for word in set(re.findall(r"\w+", text)):
        assert word in joined


def test_token_longer_than_size_is_cut():
    chunks = recursive_split("début " + "x" * 300 + " fin", 80, 10)
    assert all(len(c) <= 80 for c in chunks)
    assert sum(c.count("x") for c in chunks) >= 300 and "fin" in chunks[-1]


def test_overlap_repeats_end_of_previous_chunk():
    text = " ".join(f"phrase{i}." for i in range(200))
    chunks = recursive_split(text, 300, 60)
    assert any(c1.split()[-1] in c2 for c1, c2 in zip(chunks, chunks[1:]))


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        recursive_split("abc", 100, 100)


def test_chunk_documents_metadata(docs):
    chunks = chunk_documents(docs, size=80, overlap=10)
    assert {c.doc_id for c in chunks} == {"d1", "d2", "d3"}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks[0].for_embedding().startswith("La période d'essai\n")
