import json

from extract.data import Sample

from ft.dataset import encode, target_json, usable
from ft.infer import HFChatModel, few_shot_examples

GOLD = {"company": "ABC SDN BHD", "address": "NO 1 JALAN X", "date": "2019-01-09", "total": 31.0}


class CharTokenizer:
    """Tokeniseur factice : un token par caractère, gabarit de conversation minimal."""
    eos_token = "§"

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages) + ("<assistant>" if add_generation_prompt else "")
        return [ord(c) for c in text] if tokenize else text

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_loss_is_masked_on_prompt_and_target_is_canonical_json():
    s = Sample("r1", "ABC SDN BHD\nTOTAL 31.00", GOLD)
    e = encode(CharTokenizer(), s, max_len=100_000)
    n_answer = sum(lab != -100 for lab in e["labels"])
    assert n_answer == len(target_json(GOLD)) + 1                     # JSON + token de fin
    assert len(e["labels"]) == len(e["input_ids"])
    assert sum(lab == -100 for lab in e["labels"]) > len(s.text)     # le prompt entier est masqué
    answer = "".join(chr(i) for i, lab in zip(e["input_ids"], e["labels"]) if lab != -100)
    assert json.loads(answer.rstrip("§")) == GOLD


def test_too_long_examples_and_missing_targets_are_dropped():
    s = Sample("r1", "x" * 5000, GOLD)
    assert encode(CharTokenizer(), s, max_len=1000) is None
    assert not usable(Sample("r2", "", {**GOLD, "total": None}))


def test_few_shot_examples_are_short_training_receipts_inserted_after_system():
    samples = [Sample(f"r{i}", "LIGNE\n" * (i + 1), GOLD) for i in range(5)]
    turns = few_shot_examples(samples, 2)
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]
    assert "LIGNE" in turns[0]["content"] and json.loads(turns[1]["content"]) == GOLD
    m = object.__new__(HFChatModel)
    m.few_shot = turns
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert [x["content"] for x in m._with_examples(msgs)][0] == "S"
    assert m._with_examples(msgs)[-1]["content"] == "U" and len(m._with_examples(msgs)) == 6
