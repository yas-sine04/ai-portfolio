"""Modèle local (transformers) exposé avec la même interface `chat()` que le client LLM du projet 07.

Ainsi la fonction d'extraction du projet 10 (validation Pydantic + nouvelles tentatives) s'applique
telle quelle au modèle de base, au modèle few-shot et au modèle fine-tuné : seule la source des
réponses change.
"""
from __future__ import annotations

import time

import torch
from rag.llm import LLMResponse

from .config import ADAPTER_DIR, BASE_MODEL


class HFChatModel:
    def __init__(self, adapter: bool = False, few_shot: list[dict] | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ADAPTER_DIR).merge_and_unload()  # fusion : aucun surcoût
        self.model = model.eval()
        self.few_shot = few_shot or []
        self.model_name = f"{BASE_MODEL}{' + LoRA' if adapter else ''}{' few-shot' if few_shot else ''}"

    def _with_examples(self, messages: list[dict]) -> list[dict]:
        if not self.few_shot:
            return messages
        return messages[:1] + self.few_shot + messages[1:]  # exemples après le message système

    @torch.no_grad()
    def chat(self, messages, max_tokens: int = 250, temperature: float = 0.0, **kwargs) -> LLMResponse:
        t = time.perf_counter()
        ids = self.tok.apply_chat_template(self._with_examples(messages), add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True)
        out = self.model.generate(**ids, max_new_tokens=max_tokens, do_sample=False,
                                  pad_token_id=self.tok.eos_token_id)
        new = out[0, ids["input_ids"].shape[1]:]
        text = self.tok.decode(new, skip_special_tokens=True)
        return LLMResponse(text.strip(), int(ids["input_ids"].shape[1]), int(len(new)),
                           time.perf_counter() - t, self.model_name)


def few_shot_examples(samples, k: int) -> list[dict]:
    """k reçus d'entraînement parmi les plus courts, présentés comme des échanges déjà faits."""
    from extract.llm_extract import build_messages

    from .dataset import target_json, usable
    chosen = sorted((s for s in samples if usable(s)), key=lambda s: len(s.text))[:k]
    turns = []
    for s in chosen:
        turns += [build_messages(s.text)[1], {"role": "assistant", "content": target_json(s.gold)}]
    return turns
