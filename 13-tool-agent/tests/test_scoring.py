import pytest

from agent.evaluate import mcnemar_exact, wilson
from agent.scoring import extract_answer, parse_numbers, score

NUM = {"answer_type": "number", "gold": 42.709677, "tol": 0.1, "question": "Quel taux, en pourcentage ?"}


@pytest.mark.parametrize("text,ok", [
    ("Calcul…\nRÉPONSE : 42,71 %", True), ("RÉPONSE : 0.4271", True), ("Reponse : 42.7", True),
    ("RÉPONSE : 42.6", False), ("RÉPONSE : environ 43", False), ("", False), (None, False),
    ("Le taux est 42,71 %.", True),   # pas de ligne RÉPONSE : dernière ligne
    ("RÉPONSE : 12\nRÉPONSE : 42.71", True),
])
def test_number_scoring(text, ok):
    assert score(NUM, text) is ok


def test_fraction_only_for_percent_questions():
    item = {"answer_type": "number", "gold": 50, "tol": 0.1, "question": "Combien de clients ?"}
    assert not score(item, "RÉPONSE : 0.5")


@pytest.mark.parametrize("s,nums", [
    ("12 464 habitants", [12464]), ("352,236,667", [352236667]), ("1,234.5", [1234.5]), ("3,5 et -2", [3.5, -2]),
    ("1 099 511", [1099511]), ("−7", [-7]), ("1e3", [1000]),
])
def test_parse_numbers(s, nums):
    assert parse_numbers(s) == nums


def test_text_scoring_ignores_accents_and_case():
    item = {"answer_type": "text", "gold": ["aout 1793"], "question": "q"}
    assert score(item, "RÉPONSE : En Août 1793.")
    assert not score(item, "RÉPONSE : 1793")
    assert extract_answer("bla\nréponse : Jean Vilar") == "Jean Vilar"


def test_stats():
    lo, hi = wilson(30, 44)
    assert 0.53 < lo < 0.54 and 0.80 < hi < 0.81
    assert wilson(0, 0) == (0.0, 0.0)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(5, 5) == 1.0
