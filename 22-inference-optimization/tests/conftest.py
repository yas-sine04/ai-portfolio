"""Fixtures hors ligne : un minuscule CamemBERT aléatoire, un tokeniseur construit sur place, de fausses critiques."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

WORDS = ["film", "super", "nul", "magnifique", "ennuyeux", "acteurs", "histoire", "scénario", "génial", "raté",
         "beau", "long", "court", "drôle", "triste", "musique", "image", "rythme", "fin", "début"]


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    vocab = {t: i for i, t in enumerate(["<s>", "<pad>", "</s>", "<unk>", *WORDS])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    return PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
                                   unk_token="<unk>", cls_token="<s>", sep_token="</s>", model_max_length=128)


def _reviews(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    good, bad = ["super", "magnifique", "génial", "beau"], ["nul", "ennuyeux", "raté", "long"]
    texts = [" ".join(rng.choice(WORDS, rng.integers(3, 40))) + " " + " ".join(rng.choice(good if y else bad, 3))
             for y in labels]
    return pd.DataFrame({"review": texts, "label": labels})


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    import torch
    from transformers import CamembertConfig, CamembertForSequenceClassification

    from infer_opt import config, data
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, s in enumerate(["train", "validation", "test"]):
        _reviews(300, i).to_parquet(raw / f"{s}.parquet")
    monkeypatch.setattr(config, "RAW", raw)
    monkeypatch.setattr(config, "WORK", tmp_path / "work")
    monkeypatch.setattr(config, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(config, "DEV_N", 200)
    monkeypatch.setattr(config, "CALIBRATION_N", 32)
    (tmp_path / "reports").mkdir()
    data.split.cache_clear()
    torch.manual_seed(0)
    tok = _tokenizer()
    cfg = CamembertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                          intermediate_size=64, max_position_embeddings=140, num_labels=2, pad_token_id=1,
                          bos_token_id=0, eos_token_id=2)
    model = CamembertForSequenceClassification(cfg).eval()
    dest = tmp_path / "work" / "pytorch-fp32"
    model.save_pretrained(dest)
    tok.save_pretrained(dest)
    yield {"dir": dest, "model": model, "tok": tok, "tmp": tmp_path}
