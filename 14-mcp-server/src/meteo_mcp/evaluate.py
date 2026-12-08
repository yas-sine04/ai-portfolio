"""Évaluation de bout en bout : le LLM local (projet 13) répond aux questions météo du benchmark
  - avec les outils du serveur MCP (lancé en sous-processus, vrai protocole stdio) + la calculatrice ;
  - sans aucun outil (même modèle, référence).

  python -m meteo_mcp.evaluate --set dev     # mise au point
  python -m meteo_mcp.evaluate --set test    # une seule fois (cache : data/runs/<jeu>/<mode>/<id>.json)
  python -m meteo_mcp.evaluate --set test --report-only

La date du jour est fixée à celle de la construction du benchmark (8 décembre 2026) et donnée au modèle :
sans elle, il prenait le 3 novembre 2026 pour une date future (pilote, voir README).
Une exécution touchée par un dépassement de quota de l'API n'est pas enregistrée : elle sera rejouée.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from agent.agent import Agent
from agent.client import ChatClient
from agent.evaluate import BASELINE_PROMPT, mcnemar_exact, wilson
from agent.scoring import extract_answer, normalize_text, score as score_basic
from agent.tools import calculator_tool

from .benchmark import DEV_OUT, OUT as BENCHMARK
from .bridge import MCPToolset, meteo_server_command

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data" / "runs"
REPORTS = ROOT / "reports"
SERVER_ENV = {"METEO_SOURCE_HISTORIQUE": "recent", "METEO_CACHE_DIR": str(ROOT / "data" / "server_cache")}
MODES = ("agent_mcp", "sans_outils")
KINDS = {"day": "Valeur d'un jour", "agg": "Agrégat sur une période", "diff": "Écart entre villes",
         "which": "Comparaison de villes", "geo": "Géocodage"}

TODAY = "2026-12-08"
DATE_LINE = f"Nous sommes le 8 décembre 2026 ({TODAY}) : toute date antérieure est dans le passé."

SYSTEM_PROMPT = f"""Tu es un assistant météo qui répond en français en t'appuyant sur des outils.
{DATE_LINE}

Règles :
- Pour toute donnée météo ou géographique, appelle les outils : ne réponds jamais de mémoire. La région,
  l'altitude ou la population d'une commune s'obtiennent avec chercher_lieu (service de géocodage).
- Lis attentivement quelle grandeur est demandée (température maximale ou minimale, pluie, vent) et
  utilise la même grandeur pour chaque lieu comparé.
- Pour une période passée, utilise historique et lis son « resume » (records, dates, cumuls, jours de pluie)
  au lieu de recalculer toi-même.
- Si l'outil signale des homonymes (champ « attention ») et que le lieu choisi n'est pas celui de la
  question, rappelle l'outil avec le paramètre pays (code ISO à 2 lettres) ou des coordonnées.
- Pour un calcul (écart, différence), utilise la calculatrice.
- Si un outil renvoie une erreur, corrige ton appel. N'invente jamais une valeur.
- Termine toujours par une dernière ligne de la forme « RÉPONSE : <réponse courte> ». Écris les nombres
  en chiffres avec un point comme séparateur décimal (exemple : RÉPONSE : 12.5) et les dates au format
  AAAA-MM-JJ."""

HOMONYM_QUESTIONS = {"j05", "j06", "a01", "t05", "t06"}   # Brest, Saint-Denis, Valence, Saint-Pierre
MONTHS = {m: i + 1 for i, m in enumerate(["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
                                          "septembre", "octobre", "novembre", "decembre"])}


def parse_dates(text: str) -> set[str]:
    """Dates ISO (2026-10-04) ou en toutes lettres (4 octobre 2026, 1er novembre 2026)."""
    out = set(re.findall(r"\b(\d{4}-\d{2}-\d{2})\b", text))
    for d, m, y in re.findall(r"\b(\d{1,2})(?:er)?\s+([a-z]+)\s+(\d{4})\b", normalize_text(text)):
        if m in MONTHS:
            out.add(f"{y}-{MONTHS[m]:02d}-{int(d):02d}")
    for d, m, y in re.findall(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text):
        out.add(f"{y}-{int(m):02d}-{int(d):02d}")
    return out


def score(item: dict, text: str | None) -> bool:
    if item["answer_type"] == "date":
        return item["gold"] in parse_dates(extract_answer(text))
    return score_basic(item, text)


def load_items(set_name: str) -> list[dict]:
    path = DEV_OUT if set_name == "dev" else BENCHMARK
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def run(items: list[dict], runs: Path) -> None:
    client = ChatClient()
    for d in MODES:
        (runs / d).mkdir(parents=True, exist_ok=True)
    todo = [i for i in items if not (runs / "agent_mcp" / f"{i['id']}.json").exists()]
    if todo:
        with MCPToolset.stdio(meteo_server_command(), env=SERVER_ENV) as ts:
            agent = Agent(client, ts.tools() + [calculator_tool], system_prompt=SYSTEM_PROMPT)
            for item in todo:
                n0 = len(ts.call_log)
                res = agent.run(item["question"]).to_dict()
                res.update(id=item["id"], correct=score(item, res["answer"]), mcp_calls=ts.call_log[n0:])
                if any("quota de l'API dépassé" in s["output"] for s in res["steps"]):
                    print(f"[agent_mcp] {item['id']} quota de l'API dépassé : exécution non enregistrée", flush=True)
                    continue
                (runs / "agent_mcp" / f"{item['id']}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
                _log("agent_mcp", item, res)
    base = Agent(client, [], system_prompt=BASELINE_PROMPT + "\n" + DATE_LINE)
    for item in items:
        path = runs / "sans_outils" / f"{item['id']}.json"
        if not path.exists():
            res = base.run(item["question"]).to_dict()
            res.update(id=item["id"], correct=score(item, res["answer"]))
            path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
            _log("sans_outils", item, res)


def _log(mode, item, res):
    tools = " → ".join(s["tool"] for s in res["steps"]) or "—"
    print(f"[{mode}] {item['id']} {'OK ' if res['correct'] else 'NON'} {res['latency_s']:5.1f}s {tools} | "
          f"{extract_answer(res['answer'])[:60]} (attendu {item['gold']})", flush=True)


def report(items: list[dict], runs_dir: Path) -> dict:
    done = [i for i in items if all((runs_dir / m / f"{i['id']}.json").exists() for m in MODES)]
    items = done
    runs = {m: {i["id"]: json.loads((runs_dir / m / f"{i['id']}.json").read_text()) for i in items} for m in MODES}
    for m in MODES:   # note recalculée depuis la réponse brute
        for i in items:
            runs[m][i["id"]]["correct"] = score(i, runs[m][i["id"]]["answer"])
    rep = {"n": len(items), "modes": {}, "kinds": {}}
    for m in MODES:
        rs = list(runs[m].values())
        k = sum(r["correct"] for r in rs)
        rep["modes"][m] = {"correct": k, "accuracy": k / len(rs), "ci95": wilson(k, len(rs)),
                           "latency_median_s": statistics.median(r["latency_s"] for r in rs),
                           "llm_calls_mean": statistics.mean(r["llm_calls"] for r in rs)}
        for kind in KINDS:
            ks = [runs[m][i["id"]]["correct"] for i in items if i["kind"] == kind]
            rep["kinds"].setdefault(kind, {})[m] = f"{sum(ks)}/{len(ks)}"
    a, b = runs["agent_mcp"], runs["sans_outils"]
    only_a = [i["id"] for i in items if a[i["id"]]["correct"] and not b[i["id"]]["correct"]]
    only_b = [i["id"] for i in items if b[i["id"]]["correct"] and not a[i["id"]]["correct"]]
    rep["mcnemar"] = {"agent_seul": only_a, "sans_outils_seul": only_b, "p": mcnemar_exact(len(only_a), len(only_b))}
    calls = [c for r in a.values() for c in r["mcp_calls"]]
    steps = [s for r in a.values() for s in r["steps"]]
    rep["mcp"] = {"calls": len(calls), "by_tool": dict(Counter(c["tool"] for c in calls)),
                  "errors": sum(not c["ok"] for c in calls),
                  "latency_median_ms": round(1000 * statistics.median(c["s"] for c in calls), 1) if calls else None,
                  "latency_p90_ms": round(1000 * sorted(c["s"] for c in calls)[int(0.9 * (len(calls) - 1))], 1) if calls else None,
                  "tool_errors_returned_to_model": sum(not s["ok"] for s in steps)}
    # Homonymes : le modèle a-t-il bien ciblé la France (Brest) et La Réunion (Saint-Denis) ?
    rep["homonymes"] = {}
    for i in items:
        if "attention" in " ".join(s["output"] for s in a[i["id"]]["steps"]) or i["id"] in HOMONYM_QUESTIONS:
            args = [json.loads(s["arguments"]) for s in a[i["id"]]["steps"] if s["tool"] != "calculatrice"]
            rep["homonymes"][i["id"]] = {"appels": args, "correct": a[i["id"]]["correct"]}
    rep["failures"] = {m: [{"id": i["id"], "gold": i["gold"], "answer": extract_answer(runs[m][i["id"]]["answer"])[:100],
                            "tools": [s["tool"] for s in runs[m][i["id"]]["steps"]]}
                           for i in items if not runs[m][i["id"]]["correct"]] for m in MODES}
    return rep


def plot(rep: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = list(KINDS) + ["total"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for j, (m, color, label) in enumerate((("agent_mcp", "#2a6f97", "Agent + serveur MCP"),
                                          ("sans_outils", "#b0b7bf", "Même modèle sans outils"))):
        vals = []
        for k in kinds:
            if k == "total":
                vals.append((rep["modes"][m]["correct"], rep["n"]))
            else:
                a, b = rep["kinds"][k][m].split("/")
                vals.append((int(a), int(b)))
        x = [i + (j - 0.5) * 0.38 for i in range(len(kinds))]
        bars = ax.bar(x, [100 * a / b for a, b in vals], 0.38, color=color, label=label)
        for bar, (a, b) in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, 1.5, f"{a}/{b}", ha="center", fontsize=8,
                    color="white" if m == "agent_mcp" else "#333")
    ax.set_xticks(range(len(kinds)), [KINDS.get(k, "Total") for k in kinds], fontsize=8.5)
    ax.set_ylabel("Réponses exactes (%)")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.12), ncol=2)
    ax.set_title(f"Questions météo de test (n = {rep['n']}), une seule exécution", fontsize=10, pad=24)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test"], default="dev")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    items = load_items(args.set)
    runs_dir = RUNS / args.set
    if not args.report_only:
        run(items, runs_dir)
    rep = report(items, runs_dir)
    rep["set"] = args.set
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"eval_{args.set}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    if args.set == "test":
        (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
        plot(rep, REPORTS / "figures" / "exactitude_par_type.png")
    for m, v in rep["modes"].items():
        print(f"{m:12} {v['correct']}/{rep['n']} [{100 * v['ci95'][0]:.0f}–{100 * v['ci95'][1]:.0f} %] "
              f"latence médiane {v['latency_median_s']:.1f} s")
    print(json.dumps({k: rep[k] for k in ("kinds", "mcnemar", "mcp")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
