"""Benchmark : 3 découpages x 5 récupérateurs, sur les questions générées (et relues) + les questions
écrites à la main du projet 07.

Protocole anti-biais de sélection : les questions sont séparées (graine fixe) en deux moitiés.
La meilleure configuration est choisie sur la moitié « dev » ; sa comparaison avec la baseline
(configuration du projet 07) est faite sur la moitié « test », qui n'a servi à aucun choix.
Le classement complet, lui, est descriptif et calculé sur toutes les questions.

Usage : python -m advrag.benchmark
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rag.corpus import load_documents
from rag.embeddings import get_embedder

from .chunkers import STRATEGIES, chunk_corpus
from .config import BENCHMARK_RERANKERS, FIGURES_DIR, HEAVY_RERANKER, HANDWRITTEN_PATH, RERANK_CANDIDATES, RERANKERS, REPORTS_DIR, SEED
from .metrics import bootstrap_ci, paired_bootstrap_diff, query_metrics
from .questions import load_questions
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})


def run_retriever(retriever, questions, k: int = 10) -> tuple[list[dict], float]:
    rows, times = [], []
    for q in questions:
        t = time.perf_counter()
        hits = retriever.search(q["question"], k)
        times.append(time.perf_counter() - t)
        ranked = [retriever.spans[i] for i, _ in hits]
        rows.append({"qid": q.get("qid", q["question"][:30]), **query_metrics(ranked, q)})
    return rows, 1000 * float(np.median(times))


def handwritten_doc_hits(retriever, k: int = 5) -> float:
    qs = [q for q in json.loads(HANDWRITTEN_PATH.read_text()) if q["expected_doc"]]
    hits = [any(retriever.spans[i].doc_id == q["expected_doc"] for i, _ in retriever.search(q["question"], k))
            for q in qs]
    return float(np.mean(hits))


def split_dev_test(qids: list[str], seed: int = SEED) -> tuple[set[str], set[str]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(sorted(qids))
    half = len(order) // 2
    return set(order[:half]), set(order[half:])


def evaluate(r, strategy, spans, questions, dev, per_query) -> dict:
    rows, lat = run_retriever(r, questions)
    df = pd.DataFrame(rows)
    key = f"{strategy} | {r.name}"
    per_query[key] = df
    res = {"chunking": strategy, "retriever": r.name, "n_chunks": len(spans),
           **df.drop(columns="qid").mean().round(4).to_dict(), "latency_ms": round(lat, 1),
           "hit@5_ci95": [round(x, 3) for x in bootstrap_ci(df["hit@5"])],
           "hit@5_dev": round(float(df[df.qid.isin(dev)]["hit@5"].mean()), 4),
           "handwritten_doc_hit@5": handwritten_doc_hits(r)}
    print(f"{key:40s} hit@5 {res['hit@5']:.3f} MRR {res['mrr']:.3f} rappel_ctx@5 "
          f"{res['context_recall@5']:.3f} | {lat:7.1f} ms | main {res['handwritten_doc_hit@5']:.2f}", flush=True)
    return res


def main() -> dict:
    from sentence_transformers import CrossEncoder

    docs = load_documents()
    questions = load_questions()
    embedder = get_embedder()
    dev, test = split_dev_test([q["qid"] for q in questions])
    print(f"{len(questions)} questions ({len(dev)} dev / {len(test)} test), {len(docs)} documents")
    results, per_query = [], {}
    models = {name: CrossEncoder(RERANKERS[name], device="cpu", max_length=512) for name in BENCHMARK_RERANKERS}
    for strategy in STRATEGIES:
        spans = chunk_corpus(docs, strategy)
        bm25 = BM25Retriever(spans)
        dense = DenseRetriever(spans, embedder, cache_key=strategy)
        hybrid = HybridRetriever(bm25, dense)
        configs = [bm25, dense, hybrid]
        for rname, model in models.items():
            configs.append(RerankRetriever(hybrid, candidates=RERANK_CANDIDATES, label=f"hybrid+{rname}",
                                           model=model))
        for r in configs:
            results.append(evaluate(r, strategy, spans, questions, dev, per_query))

    # Reranker lourd : uniquement sur le découpage qui réussit le mieux avec MiniLM sur la moitié dev
    light = [r for r in results if r["retriever"] == f"hybrid+{BENCHMARK_RERANKERS[0]}"]
    best_chunking = max(light, key=lambda r: r["hit@5_dev"])["chunking"]
    spans = chunk_corpus(docs, best_chunking)
    hybrid = HybridRetriever(BM25Retriever(spans), DenseRetriever(spans, embedder, cache_key=best_chunking))
    heavy = RerankRetriever(hybrid, RERANKERS[HEAVY_RERANKER], RERANK_CANDIDATES, label=f"hybrid+{HEAVY_RERANKER}")
    results.append(evaluate(heavy, best_chunking, spans, questions, dev, per_query))

    lb = pd.DataFrame(results).sort_values("hit@5", ascending=False).reset_index(drop=True)
    lb.to_csv(REPORTS_DIR / "benchmark.csv", index=False)
    pd.concat({k: v for k, v in per_query.items()}, names=["config"]).to_csv(REPORTS_DIR / "per_query.csv")
    baseline = "recursive | dense"           # configuration du projet 07
    by_dev = lb.sort_values(["hit@5_dev", "mrr"], ascending=False).iloc[0]
    best = f"{by_dev['chunking']} | {by_dev['retriever']}"
    comparisons = {}
    for metric in ["hit@5", "mrr", "context_recall@5"]:
        a = per_query[best][per_query[best].qid.isin(test)][metric].to_numpy()
        b = per_query[baseline][per_query[baseline].qid.isin(test)][metric].to_numpy()
        d, lo, hi, p = paired_bootstrap_diff(a, b)
        comparisons[metric] = {"best": round(float(a.mean()), 4), "baseline": round(float(b.mean()), 4),
                               "diff": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_value": round(p, 4)}
    report = {"n_questions": len(questions), "n_dev": len(dev), "n_test": len(test), "baseline": baseline,
              "best_selected_on_dev": best, "best_vs_baseline_on_test": comparisons,
              "leaderboard": lb.to_dict(orient="records")}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    plot(lb)
    print(f"Meilleure configuration (dev) : {best}")
    print(json.dumps(comparisons, indent=2))
    return report


def plot(lb: pd.DataFrame) -> None:
    order = ["bm25", "dense", "hybrid_rrf", "hybrid+mmarco-minilm", f"hybrid+{HEAVY_RERANKER}"]
    labels = ["BM25", "Dense (E5)", "Hybride RRF", "Hybride + rerank\nMiniLM (118 M)", "Hybride + rerank\nBGE-M3 (568 M)"]
    colors = {"fixed_size": "#9ca3af", "recursive": "#2563eb", "by_heading": "#16a34a"}
    names = {"fixed_size": "taille fixe", "recursive": "récursif", "by_heading": "par intertitres"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, metric, title in zip(axes[:2], ["hit@5", "mrr"], ["Passage pertinent dans le top 5 (hit@5)", "MRR@10"]):
        x = np.arange(len(order))
        for i, (strat, color) in enumerate(colors.items()):
            d = lb[lb.chunking == strat].set_index("retriever").reindex(order)
            ax.bar(x + (i - 1) * 0.27, d[metric], 0.27, color=color, label=names[strat])
            if metric == "hit@5":
                ci = np.array([c if isinstance(c, list) else [np.nan, np.nan] for c in d["hit@5_ci95"]])
                ax.errorbar(x + (i - 1) * 0.27, d[metric], yerr=[d[metric] - ci[:, 0], ci[:, 1] - d[metric]],
                            fmt="none", ecolor="black", elinewidth=0.7, capsize=2)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.set_title(title)
    axes[0].legend(title="découpage", fontsize=8, ncol=3, loc="upper left", frameon=False)
    ax = axes[2]
    for strat, color in colors.items():
        d = lb[lb.chunking == strat]
        ax.scatter(d["latency_ms"], d["hit@5"], color=color, s=40, label=names[strat])
    heavy_rows = lb[lb.retriever == f"hybrid+{HEAVY_RERANKER}"]
    annotated = heavy_rows.chunking.iloc[0] if len(heavy_rows) else "recursive"
    for _, r in lb[lb.chunking == annotated].iterrows():
        ax.annotate(r["retriever"].replace("hybrid+", "rerank "), (r["latency_ms"], r["hit@5"]), fontsize=7,
                    xytext=(4, -10), textcoords="offset points")
    ax.set_xscale("log")
    ax.set(xlabel="latence médiane par requête (ms, CPU, échelle log)", ylabel="hit@5",
           title="Compromis qualité / latence")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "benchmark.png", bbox_inches="tight", dpi=120)
    plt.close(fig)


def replot() -> None:
    """Redessine la figure à partir de reports/metrics.json, sans relancer le benchmark."""
    plot(pd.DataFrame(json.loads((REPORTS_DIR / "metrics.json").read_text())["leaderboard"]))


if __name__ == "__main__":
    import sys
    replot() if "--replot" in sys.argv else main()
