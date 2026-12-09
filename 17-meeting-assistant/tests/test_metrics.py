import pytest

from meeting import metrics


def test_normalizer_removes_fillers_and_case():
    assert metrics.normalize("Um, OK. Twenty-five Euros!") == metrics.normalize("ok 25 euros")


def test_word_errors_counts():
    c = metrics.word_errors("the budget is tight", "the budget was very tight")
    assert (c["sub"], c["del"], c["ins"], c["n_ref"]) == (1, 0, 1, 4)
    assert metrics.wer_from(c) == pytest.approx(0.5)
    assert metrics.word_errors("", "hello")["ins"] == 1
    assert metrics.word_errors("hello there", "")["del"] == 2


def test_wer_is_pooled_over_documents():
    a = {"sub": 1, "del": 0, "ins": 0, "n_ref": 10}
    b = {"sub": 0, "del": 0, "ins": 0, "n_ref": 90}
    assert metrics.wer_from([a, b]) == pytest.approx(0.01)


def test_cpwer_finds_best_speaker_permutation():
    ref = {"A": "hello everyone let's start", "B": "the budget is tight"}
    hyp = {"SPK_1": "the budget is tight", "SPK_0": "hello everyone let's start"}
    c = metrics.cp_word_errors(ref, hyp)
    assert metrics.wer_from(c) == 0 and c["mapping"] == {"A": "SPK_0", "B": "SPK_1"}


def test_cpwer_counts_misattributed_and_missing_speakers():
    ref = {"A": "red green blue black", "B": "white pink"}
    # les mots de B attribués à A : 2 insertions côté A, B sans correspondant → 2 suppressions
    c = metrics.cp_word_errors(ref, {"X": "red green blue black white pink"})
    assert (c["del"], c["ins"], c["sub"]) == (2, 2, 0) and metrics.wer_from(c) == pytest.approx(4 / 6)
    # un locuteur prédit en trop, mais vide, ne coûte rien ; l'ordre des mots par locuteur est conservé
    c = metrics.cp_word_errors(ref, {"X": "red green blue black", "Y": "", "Z": "white pink"})
    assert metrics.wer_from(c) == 0


def test_der_perfect_permuted_and_single_speaker():
    ref = [(0, 10, "A"), (10, 20, "B")]
    assert metrics.der_components(ref, [(0, 10, "x"), (10, 20, "y")], collar=0)["der"] == 0
    one = metrics.der_components(ref, [(0, 20, "x")], collar=0)
    assert one["confusion"] == pytest.approx(10) and one["der"] == pytest.approx(0.5)
    miss = metrics.der_components(ref, [(0, 10, "x")], collar=0)
    assert miss["missed"] == pytest.approx(10)


def test_der_collar_forgives_boundaries():
    ref = [(0, 10, "A"), (10, 20, "B")]
    hyp = [(0, 10.2, "x"), (10.2, 20, "y")]
    assert metrics.der_components(ref, hyp, collar=0)["der"] > 0
    assert metrics.der_components(ref, hyp, collar=0.25)["der"] == pytest.approx(0, abs=1e-9)


def test_der_pooled():
    comps = [{"total": 10, "missed": 1, "false_alarm": 0, "confusion": 1},
             {"total": 30, "missed": 0, "false_alarm": 2, "confusion": 0}]
    assert metrics.der_from(comps)["der"] == pytest.approx(4 / 40)


def test_rouge_and_stats():
    assert metrics.rouge("the group met", "the group met")["rouge1"] == pytest.approx(1)
    assert metrics.rouge("the group met", "nothing alike")["rouge2"] == 0
    lo, hi = metrics.bootstrap_ci([1, 2, 3, 4, 5])
    assert 1 <= lo < 3 < hi <= 5
    lo, hi = metrics.bootstrap_ratio_ci([1, 1, 1], [10, 10, 10])
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.1)
    t = metrics.paired_test([0.3, 0.4, 0.5, 0.6], [0.2, 0.3, 0.3, 0.5])
    assert t["wins"] == 4 and t["mean_diff"] > 0
