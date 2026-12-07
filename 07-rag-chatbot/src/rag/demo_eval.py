"""Évaluation de démonstration de bout en bout (15 questions, dont 3 hors périmètre).

Mesure : présence de la bonne fiche dans les sources (hit@k), taux de réponses citées,
refus corrects hors périmètre, latence et tokens. L'évaluation approfondie est dans les projets 08 et 09.

Usage : python -m rag.demo_eval              # interroge le LLM (≈ 5 min sur CPU)
        python -m rag.demo_eval --from-cache # recalcule métriques et figure depuis reports/demo_answers.json

Si reports/manual_review.json existe (verdict par question : correct / partiel / incorrect / refus),
la part de réponses correctes est ajoutée aux métriques.
"""
from __future__ import annotations

import argparse
import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import FIGURES_DIR, PROJECT_DIR, REPORTS_DIR
from .pipeline import is_refusal


def run_questions() -> list[dict]:
    from .service import default_pipeline

    questions = json.loads((PROJECT_DIR / "data" / "demo_questions.json").read_text())
    pipe = default_pipeline()
    rows = []
    for q in questions:
        a = pipe.ask(q["question"])
        in_scope = q["expected_doc"] is not None
        docs = [s.chunk_id.rsplit("-", 1)[0] for s in a.sources]
        rows.append({**a.to_dict(), "expected_doc": q["expected_doc"], "in_scope": in_scope,
                     "hit": (q["expected_doc"] in docs) if in_scope else None})
        print(f"[{'OK ' if (rows[-1]['hit'] if in_scope else a.refused) else 'KO '}] "
              f"{a.timings['total_s']:5.1f}s refus={a.refused} cites={a.cited} | {q['question']}")
    pipe.retriever.store.close()
    return rows


def compute_metrics(rows: list[dict], review: dict[str, str] | None = None) -> dict:
    for r in rows:  # la détection de refus fait foi, même pour des réponses en cache
        r["refused"] = is_refusal(r["answer"])
        if r["refused"]:
            r["cited"] = []
    ins = [r for r in rows if r["in_scope"]]
    outs = [r for r in rows if not r["in_scope"]]
    answered = [r for r in ins if not r["refused"]]
    lat = [r["timings"]["total_s"] for r in rows]
    metrics = {
        "n_questions": len(rows), "n_in_scope": len(ins), "n_out_of_scope": len(outs),
        "hit_at_k": sum(r["hit"] for r in ins) / len(ins),
        "answered_in_scope": len(answered) / len(ins),
        "cited_when_answered": sum(bool(r["cited"]) for r in answered) / max(1, len(answered)),
        "refusal_out_of_scope": sum(r["refused"] for r in outs) / len(outs),
        "latency_p50_s": statistics.median(lat), "latency_max_s": max(lat),
        "retrieval_p50_ms": 1000 * statistics.median(r["timings"]["retrieval_s"] for r in rows),
        "prompt_tokens_mean": statistics.mean(r["usage"]["prompt_tokens"] for r in rows),
        "completion_tokens_mean": statistics.mean(r["usage"]["completion_tokens"] for r in rows),
    }
    if review:
        verdicts = [review[r["question"]] for r in ins if r["question"] in review]
        if len(verdicts) == len(ins):
            for v in ("correct", "partiel", "incorrect", "refus"):
                metrics[f"review_{v}"] = verdicts.count(v)
    return metrics


def main(from_cache: bool = False) -> dict:
    if from_cache:
        rows = json.loads((REPORTS_DIR / "demo_answers.json").read_text())
    else:
        rows = run_questions()
    review_path = REPORTS_DIR / "manual_review.json"
    review = ({k: v["verdict"] for k, v in json.loads(review_path.read_text()).items() if not k.startswith("_")}
              if review_path.exists() else None)
    metrics = compute_metrics(rows, review)
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "demo_answers.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    md = ["# Réponses de démonstration (générées par Qwen3-4B en local)\n"]
    for r in rows:
        md.append(f"## {r['question']}\n\n{r['answer']}\n")
        md += [f"- [{s['number']}] [{s['title']}]({s['url']}) (score {s['score']:.3f})"
               + (" **cité**" if s["number"] in r["cited"] else "") for s in r["sources"]]
        md.append(f"\n*{r['timings']['total_s']} s · {r['usage']['prompt_tokens']} + "
                  f"{r['usage']['completion_tokens']} tokens*\n")
    (REPORTS_DIR / "demo_answers.md").write_text("\n".join(md))

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ret = [1000 * r["timings"]["retrieval_s"] for r in rows]
    gen = [r["timings"]["generation_s"] for r in rows]
    ax.barh(range(len(rows)), gen, color="#2563eb", label="génération LLM (s)")
    ax.set_yticks(range(len(rows)), [r["question"][:48] + "…" for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("secondes (CPU 4 cœurs, Qwen3-4B Q4)")
    ax.set_title(f"Latence par question : récupération ~{statistics.median(ret):.0f} ms, "
                 f"génération ~{statistics.median(gen):.0f} s")
    ax.legend(loc="lower right")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "latency.png", bbox_inches="tight", dpi=120)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-cache", action="store_true")
    main(parser.parse_args().from_cache)
