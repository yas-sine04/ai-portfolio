"""Évaluation : agent avec outils vs même modèle sans outils, sur le benchmark (ou le jeu de mise au point).

Chaque exécution est mise en cache (data/runs/<jeu>/<mode>/<id>.json) : une interruption reprend là où
elle s'est arrêtée, et le rapport se régénère sans rappeler le modèle (--report-only).

  python -m agent.evaluate --set dev            # mise au point du prompt et des outils
  python -m agent.evaluate --set test           # une seule fois, pour le rapport
  python -m agent.evaluate --set test --report-only
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter

from .agent import Agent, default_tools
from .build_benchmark import DEV_FILE
from .client import ChatClient
from .config import BENCHMARK, FIGURES_DIR, REPORTS_DIR, RUNS_DIR
from .scoring import extract_answer, score

_ANSWER_LINE = re.compile(r"R[ÉE]PONSE\s*:", re.IGNORECASE)

BASELINE_PROMPT = """Tu es un assistant qui répond à des questions en français. Tu n'as accès à aucun outil :
réponds avec tes connaissances et ton raisonnement, de façon concise.
Termine toujours par une dernière ligne de la forme « RÉPONSE : <réponse courte> ». Écris les nombres
en chiffres avec un point comme séparateur décimal (exemple : RÉPONSE : 1234.56)."""

MODES = ("agent", "sans_outils")
CATEGORIES = ("calcul", "sql", "wikipedia", "multi")


def load(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_all(items: list[dict], set_name: str, modes=MODES, offline_wiki: bool = False) -> None:
    client = ChatClient()
    agents = {"agent": Agent(client, default_tools(offline_wiki=offline_wiki)),
              "sans_outils": Agent(client, [], system_prompt=BASELINE_PROMPT)}
    for mode in modes:
        out_dir = RUNS_DIR / set_name / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            path = out_dir / f"{item['id']}.json"
            if path.exists():
                continue
            res = agents[mode].run(item["question"]).to_dict()
            res["id"], res["correct"] = item["id"], score(item, res["answer"])
            path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            tools = " → ".join(s["tool"] for s in res["steps"]) or "—"
            print(f"[{mode}] {item['id']} {'OK ' if res['correct'] else 'NON'} {res['latency_s']:5.1f}s "
                  f"{tools} | {extract_answer(res['answer'])[:70]}", flush=True)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """p bilatéral exact (binomial) sur les paires discordantes."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load_runs(items, set_name) -> dict[str, dict[str, dict]]:
    runs = {}
    for mode in MODES:
        d = RUNS_DIR / set_name / mode
        runs[mode] = {i["id"]: json.loads((d / f"{i['id']}.json").read_text())
                      for i in items if (d / f"{i['id']}.json").exists()}
    return runs


def rescore(items, runs) -> None:
    """La note est recalculée depuis la réponse brute (le cache garde la réponse, pas seulement la note)."""
    by_id = {i["id"]: i for i in items}
    for mode in runs:
        for rid, r in runs[mode].items():
            r["correct"] = score(by_id[rid], r["answer"])


def report(items: list[dict], set_name: str) -> dict:
    runs = load_runs(items, set_name)
    rescore(items, runs)
    ids = [i["id"] for i in items if all(i["id"] in runs[m] for m in MODES)]
    by_id = {i["id"]: i for i in items}
    rep = {"set": set_name, "n": len(ids), "modes": {}, "categories": {}}
    for mode in MODES:
        rs = [runs[mode][i] for i in ids]
        k = sum(r["correct"] for r in rs)
        rep["modes"][mode] = {
            "accuracy": k / len(rs), "correct": k, "ci95": wilson(k, len(rs)),
            "latency_median_s": statistics.median(r["latency_s"] for r in rs),
            "latency_p90_s": sorted(r["latency_s"] for r in rs)[int(0.9 * (len(rs) - 1))],
            "llm_calls_mean": statistics.mean(r["llm_calls"] for r in rs),
            "tokens_mean": statistics.mean(r["prompt_tokens"] + r["completion_tokens"] for r in rs),
            "stopped_by_limit": sum(r["stop_reason"] != "réponse" for r in rs),
            "no_answer_line": [r["id"] for r in rs if not _ANSWER_LINE.search(r["answer"] or "")],
        }
        for cat in CATEGORIES:
            cs = [runs[mode][i] for i in ids if by_id[i]["category"] == cat]
            kc = sum(r["correct"] for r in cs)
            rep["categories"].setdefault(cat, {})[mode] = {"correct": kc, "n": len(cs), "ci95": wilson(kc, len(cs))}
    a, b = runs["agent"], runs["sans_outils"]
    only_agent = [i for i in ids if a[i]["correct"] and not b[i]["correct"]]
    only_base = [i for i in ids if b[i]["correct"] and not a[i]["correct"]]
    rep["mcnemar"] = {"agent_seul": only_agent, "sans_outils_seul": only_base,
                      "p": mcnemar_exact(len(only_agent), len(only_base))}
    # Même test sans les questions qui exigent la base de données (impossibles sans outil par construction)
    no_db = [i for i in ids if "sql" not in by_id[i]["source"]]
    oa = [i for i in no_db if a[i]["correct"] and not b[i]["correct"]]
    ob = [i for i in no_db if b[i]["correct"] and not a[i]["correct"]]
    rep["mcnemar_sans_base"] = {"n": len(no_db), "agent": sum(a[i]["correct"] for i in no_db),
                                "sans_outils": sum(b[i]["correct"] for i in no_db),
                                "agent_seul": len(oa), "sans_outils_seul": len(ob), "p": mcnemar_exact(len(oa), len(ob))}
    # Usage des outils par l'agent
    steps = [s for i in ids for s in a[i]["steps"]]
    used_expected = [i for i in ids if set(by_id[i]["expected_tools"]) <= {s["tool"] for s in a[i]["steps"]}]
    rep["tools"] = {
        "calls": len(steps), "calls_by_tool": dict(Counter(s["tool"] for s in steps)),
        "errors": sum(not s["ok"] for s in steps),
        "errors_by_tool": dict(Counter(s["tool"] for s in steps if not s["ok"])),
        "duplicates": sum(s["output"].startswith("Appel identique") for s in steps),
        "expected_tools_used": len(used_expected),
        "accuracy_if_expected_used": (sum(a[i]["correct"] for i in used_expected) / len(used_expected)
                                      if used_expected else None),
        "no_tool_answers": [i for i in ids if not a[i]["steps"]],
    }
    rep["failures"] = {m: [{"id": i, "category": by_id[i]["category"], "gold": by_id[i]["gold"],
                            "answer": extract_answer(runs[m][i]["answer"])[:120],
                            "tools": [s["tool"] for s in runs[m][i]["steps"]]}
                           for i in ids if not runs[m][i]["correct"]] for m in MODES}
    return rep


def plot(rep: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"agent": "Agent avec outils", "sans_outils": "Même modèle sans outils"}
    colors = {"agent": "#2a6f97", "sans_outils": "#b0b7bf"}
    cats = list(CATEGORIES) + ["total"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    w = 0.38
    for j, mode in enumerate(MODES):
        vals, lo, hi = [], [], []
        for cat in cats:
            if cat == "total":
                m = rep["modes"][mode]
                k, n, ci = m["correct"], rep["n"], m["ci95"]
            else:
                c = rep["categories"][cat][mode]
                k, n, ci = c["correct"], c["n"], c["ci95"]
            p = k / n if n else 0
            vals.append(100 * p)
            lo.append(100 * (p - ci[0]))
            hi.append(100 * (ci[1] - p))
        x = [i + (j - 0.5) * w for i in range(len(cats))]
        bars = ax.bar(x, vals, w, yerr=[lo, hi], capsize=3, color=colors[mode], label=labels[mode],
                      error_kw={"elinewidth": 1, "ecolor": "#555"})
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8,
                    color="white" if mode == "agent" else "#333")
    names = {"calcul": "Calcul", "sql": "SQL (base clients)", "wikipedia": "Faits (Wikipédia)",
             "multi": "Multi-outils", "total": "Total"}
    ns = {c: rep["categories"][c]["agent"]["n"] for c in CATEGORIES} | {"total": rep["n"]}
    ax.set_xticks(range(len(cats)), [f"{names[c]}\n(n={ns[c]})" for c in cats], fontsize=9)
    ax.set_ylabel("Réponses exactes (%)")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.12), ncol=2, fontsize=9)
    ax.set_title("Exactitude par type de question (IC 95 % de Wilson)", fontsize=10, pad=24)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test"], default="dev")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--offline-wiki", action="store_true", help="rejouer uniquement depuis le cache Wikipédia")
    args = ap.parse_args()
    items = load(DEV_FILE if args.set == "dev" else BENCHMARK)
    if not args.report_only:
        run_all(items, args.set, offline_wiki=args.offline_wiki)
    rep = report(items, args.set)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"eval_{args.set}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    if args.set == "test":
        plot(rep, FIGURES_DIR / "exactitude_par_categorie.png")
    for mode, m in rep["modes"].items():
        print(f"{mode:12} {m['correct']}/{rep['n']} = {100 * m['accuracy']:.1f} % "
              f"[{100 * m['ci95'][0]:.0f}–{100 * m['ci95'][1]:.0f}] ; latence médiane {m['latency_median_s']:.1f} s")
    print("McNemar p =", round(rep["mcnemar"]["p"], 5), "| outils :", rep["tools"])


if __name__ == "__main__":
    main()
