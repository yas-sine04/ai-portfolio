import datetime as dt
import json

import pytest
from pydantic import ValidationError
from rag.llm import LLMResponse

from extract import baseline, cli
from extract.data import Sample, build_samples, parse_amount, parse_date, split
from extract.llm_extract import extract, parse_json
from extract.normalize import field_match, norm_text, similarity
from extract.schema import Receipt

OCR = [{"label": "company", "text": "ABC HO TRADING SDN BHD"}, {"label": "other", "text": "(123456-X)"},
       {"label": "address", "text": "NO.2, JALAN HARMONI 3/2,"}, {"label": "address", "text": "81100 JOHOR BAHRU"},
       {"label": "other", "text": "TEL: 07-1234567"}, {"label": "date", "text": "DATE: 09/01/2019 10:30"},
       {"label": "other", "text": "SUBTOTAL 29.25"}, {"label": "other", "text": "GST 6% 1.75"},
       {"label": "other", "text": "TOTAL:"}, {"label": "total", "text": "RM 31.00"},
       {"label": "other", "text": "CASH 50.00"}, {"label": "other", "text": "CHANGE 19.00"}]


class ScriptedLLM:
    """Renvoie successivement les réponses fournies et mémorise les appels."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def chat(self, messages, max_tokens=400, temperature=0.0, **kw):
        self.calls.append({"messages": messages, **kw})
        return LLMResponse(self.answers.pop(0), 500, 40, 0.1, "fake")


def test_date_and_amount_parsing():
    assert parse_date("DATE: 09/01/2019 10:30") == dt.date(2019, 1, 9)        # jour avant mois
    assert parse_date("25-12-18 20:13") == dt.date(2018, 12, 25)
    assert parse_date("2018-03-14") == dt.date(2018, 3, 14)
    assert parse_date("15 Jun 2017 12:01") == dt.date(2017, 6, 15)
    assert parse_date("31/02/2018") is None and parse_date("pas de date") is None
    assert parse_amount("NETT TOTAL: $1,208.20") == 1208.20 and parse_amount("TOTAL") is None


def test_gold_is_built_from_labels_only():
    s = build_samples([OCR])[0]
    assert s.gold == {"company": "ABC HO TRADING SDN BHD", "address": "NO.2, JALAN HARMONI 3/2, 81100 JOHOR BAHRU",
                      "date": "2019-01-09", "total": 31.0}
    assert "company" not in s.text and s.text.splitlines()[0] == "ABC HO TRADING SDN BHD"


def test_split_is_by_store_without_leakage():
    samples = [Sample(f"r{i}", "", {"company": f"SHOP {i % 100}", "address": "", "date": None, "total": 1.0})
               for i in range(400)]
    parts = split(samples, seed=1)
    stores = {k: {s.gold["company"] for s in v} for k, v in parts.items()}
    assert not (stores["test"] & stores["train"]) and not (stores["dev"] & stores["train"])
    assert len(parts["dev"]) == 30 and len(parts["test"]) == 120
    assert max(sum(s.gold["company"] == c for s in parts["test"]) for c in stores["test"]) <= 3


def test_normalization_and_matching():
    assert norm_text("Abc Ho Trading Sdn. Bhd.") == norm_text("ABC HO TRADING SDN BHD")
    assert field_match("total", "31.00", 31.0) and not field_match("total", 31.05, 31.0)
    assert field_match("date", dt.date(2019, 1, 9), "2019-01-09") and not field_match("date", None, "2019-01-09")
    assert similarity("ABC TRADING", "ABC TRADNG") > 0.9


def test_rules_baseline_skips_tax_and_cash():
    p = baseline.extract(build_samples([OCR])[0].text)
    assert p["company"] == "ABC HO TRADING SDN BHD" and p["date"] == "2019-01-09" and p["total"] == 31.0
    assert p["address"] == "NO.2, JALAN HARMONI 3/2, 81100 JOHOR BAHRU"


def test_schema_rejects_implausible_values():
    ok = Receipt.model_validate({"company": "ABC", "address": "NO 2 JALAN X", "date": "2019-01-09", "total": "31.00"})
    assert ok.total == 31 and ok.date == dt.date(2019, 1, 9)
    with pytest.raises(ValidationError):   # 09/01/2019 mal lu comme année 0901
        Receipt.model_validate({"company": "ABC", "address": "NO 2 JALAN X", "date": "0901-01-20", "total": 1})
    with pytest.raises(ValidationError):
        Receipt.model_validate({"company": "ABC", "address": "NO 2 JALAN X", "date": None, "total": -5})
    with pytest.raises(ValidationError):   # clé inattendue
        Receipt.model_validate({"company": "ABC", "address": "NO 2 JALAN X", "date": None, "total": 1, "tax": 0})


def test_parse_json_tolerates_code_fences():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json("désolé")


GOOD = json.dumps({"company": "ABC HO TRADING SDN BHD", "address": "NO.2, JALAN HARMONI 3/2, 81100 JOHOR BAHRU",
                   "date": "2019-01-09", "total": 31.0})


def test_retry_feeds_validation_error_back():
    llm = ScriptedLLM('{"company": "ABC", "address": "NO 2", "date": "2019-01-09"}', GOOD)
    r = extract(llm, "texte", "prompt")
    assert r.receipt is not None and r.attempts == 2 and len(r.errors) == 1
    feedback = llm.calls[1]["messages"][-1]["content"]
    assert "invalid" in feedback and "total" in feedback       # le message d'erreur nomme le champ manquant
    assert r.prompt_tokens == 1000


def test_gives_up_after_max_retries_and_grammar_mode_sends_schema():
    llm = ScriptedLLM("non", "toujours non", "encore non")
    r = extract(llm, "texte", "grammar", max_retries=2)
    assert r.receipt is None and r.attempts == 3 and r.to_dict()["pred"]["total"] is None
    fmt = llm.calls[0]["response_format"]
    assert fmt["type"] == "json_schema" and set(fmt["json_schema"]["schema"]["required"]) == {"company", "address", "date", "total"}


def test_cli_rules_mode(tmp_path, capsys):
    f = tmp_path / "recu.txt"
    f.write_text(build_samples([OCR])[0].text)
    assert cli.main([str(f), "--mode", "rules"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 31.0


def test_error_analysis_separates_registration_numbers_and_rounding():
    from extract.errors import analyze, strip_reg_number
    assert strip_reg_number("AEON CO. (M) BHD. (126926-H)") == strip_reg_number("AEON CO. (M) BHD")
    assert strip_reg_number("99 SPEED MART S/B (519537-X)") == norm_text("99 SPEED MART S/B")
    gold = [Sample("a", "", {"company": "X SDN BHD (123456-A)", "address": "", "date": None, "total": 26.82}),
            Sample("b", "", {"company": "Y SDN BHD", "address": "", "date": None, "total": 10.0})]
    preds = {"a": {"company": "X SDN BHD", "total": 26.8}, "b": {"company": "Z", "total": 12.0}}
    r = analyze(gold, preds)
    assert (r["company_errors"], r["company_errors_reg_number_only"]) == (2, 1)
    assert (r["total_errors"], r["total_errors_rounding"]) == (2, 1)
