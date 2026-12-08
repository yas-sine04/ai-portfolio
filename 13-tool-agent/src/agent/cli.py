"""Démo en ligne de commande : pose une question (ou lance une session interactive) et affiche la trace
de l'agent (outils appelés, arguments, résultats) au fil de l'eau.

  toolagent "Quel est le taux de résiliation des clients en contrat mensuel ?"
  toolagent                      # mode interactif
  toolagent --sans-outils "…"    # même modèle, sans outils (pour comparer)
"""
from __future__ import annotations

import argparse
import json

from rich.console import Console
from rich.panel import Panel

from .agent import Agent, default_tools
from .client import ChatClient
from .evaluate import BASELINE_PROMPT

console = Console()


def show_step(step) -> None:
    try:
        args = ", ".join(f"{k}={v!r}" for k, v in json.loads(step.arguments).items())
    except (json.JSONDecodeError, AttributeError):
        args = step.arguments
    out = step.output if len(step.output) < 700 else step.output[:700] + " […]"
    console.print(Panel(out, title=f"[bold]{step.tool}[/]({args})", title_align="left",
                        border_style="green" if step.ok else "red", subtitle=f"{step.latency_s:.2f} s"))


def ask(agent: Agent, question: str) -> None:
    with console.status("Le modèle réfléchit…"):
        res = agent.run(question)
    console.print(Panel(res.answer or "(pas de réponse)", title="Réponse", border_style="blue"))
    console.print(f"[dim]{res.llm_calls} appel(s) au modèle, {len(res.steps)} appel(s) d'outils, "
                  f"{res.prompt_tokens + res.completion_tokens} jetons, {res.latency_s:.1f} s[/]")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Agent à outils (calculatrice, SQL, Wikipédia) sur un LLM local")
    ap.add_argument("question", nargs="*")
    ap.add_argument("--sans-outils", action="store_true", help="même modèle, sans aucun outil")
    ap.add_argument("--hors-ligne", action="store_true", help="Wikipédia depuis le cache uniquement")
    args = ap.parse_args(argv)
    client = ChatClient()
    agent = (Agent(client, [], system_prompt=BASELINE_PROMPT) if args.sans_outils
             else Agent(client, default_tools(offline_wiki=args.hors_ligne), on_step=show_step))
    if args.question:
        ask(agent, " ".join(args.question))
        return
    console.print("[bold]Agent à outils[/] — calculatrice, base SQL des clients, Wikipédia. Ctrl-D pour quitter.")
    while True:
        try:
            q = console.input("[bold cyan]? [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            ask(agent, q)


if __name__ == "__main__":
    main()
