"""Génère les réponses des deux systèmes sur les questions de TEST du projet 08.

Reprenable : les réponses déjà présentes dans data/answers.jsonl ne sont pas régénérées.
Usage : python -m rageval.generate
"""
from __future__ import annotations

import json

from advrag.benchmark import split_dev_test
from advrag.questions import load_questions
from rag.corpus import load_documents
from rag.embeddings import get_embedder
from rag.llm import OpenAICompatibleLLM
from rag.pipeline import RAGPipeline

from .config import ANSWERS_PATH, K, systems
from .systems import SpanRetrieverAdapter, build_retriever


def eval_questions() -> list[dict]:
    qs = load_questions()
    _, test = split_dev_test([q["qid"] for q in qs])
    return [q for q in qs if q["qid"] in test]


def load_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def main() -> None:
    questions = eval_questions()
    docs, embedder, llm = load_documents(), get_embedder(), OpenAICompatibleLLM()
    done = {(r["system"], r["qid"]) for r in load_jsonl(ANSWERS_PATH)}
    ANSWERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for system, spec in systems().items():
        adapter = SpanRetrieverAdapter(build_retriever(spec, docs, embedder))
        pipe = RAGPipeline(adapter, llm, k=K)
        for q in questions:
            if (system, q["qid"]) in done:
                continue
            a = pipe.ask(q["question"])
            row = {"system": system, "spec": spec, "qid": q["qid"], "question": q["question"],
                   "reference": q["answer"], "gold": {"doc_id": q["doc_id"], "start": q["start"], "end": q["end"]},
                   "answer": a.text, "refused": a.refused, "cited": a.cited,
                   "contexts": [{"doc_id": s.doc_id, "start": s.start, "end": s.end, "title": s.title, "text": s.text}
                                for s in adapter.last],
                   "timings": a.timings, "usage": a.usage}
            with ANSWERS_PATH.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{system}] {a.timings['total_s']:5.1f}s refus={a.refused} | {q['question'][:80]}", flush=True)


if __name__ == "__main__":
    main()
