"""Exemples d'entraînement au format conversationnel, avec perte calculée UNIQUEMENT sur la réponse.

Le prompt (consignes + OCR du reçu) est identique à celui du projet 10 ; la réponse attendue est le JSON
de vérité terrain. Les tokens du prompt reçoivent l'étiquette -100 : le modèle apprend à produire le
JSON, pas à recopier le reçu.
"""
from __future__ import annotations

import json

from extract.llm_extract import build_messages


def target_json(gold: dict) -> str:
    return json.dumps({"company": gold["company"], "address": gold["address"], "date": gold["date"],
                       "total": gold["total"]}, ensure_ascii=False)


def usable(sample) -> bool:
    return sample.gold["total"] is not None  # 2 reçus sans total étiqueté : pas de cible complète


def encode(tokenizer, sample, max_len: int) -> dict | None:
    """input_ids et labels (-100 sur le prompt) ; None si l'exemple dépasse max_len tokens."""
    messages = build_messages(sample.text)
    # Gabarit appliqué en texte puis tokenisé : le type de retour de apply_chat_template(tokenize=True)
    # varie selon les versions de transformers (liste ou BatchEncoding).
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(target_json(sample.gold) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    ids = list(prompt_ids) + list(answer_ids)
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + list(answer_ids)}
