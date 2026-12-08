"""Boucle d'agent explicite (sans framework) : le modèle choisit des outils, on les exécute, on lui
renvoie les résultats, jusqu'à une réponse finale ou la limite d'étapes.

Garde-fous :
  - nombre maximal d'appels au modèle par question (MAX_STEPS) ; au-delà, on demande une réponse
    finale sans outils plutôt que de boucler ;
  - toute erreur d'outil (argument invalide, requête refusée, réseau) est renvoyée au modèle sous forme
    de texte : il peut se corriger, et l'agent ne plante jamais ;
  - un appel identique à un appel déjà fait n'est pas réexécuté : le modèle est prévenu ;
  - les sorties d'outils sont tronquées (TOOL_OUTPUT_CHARS) pour ne pas saturer le contexte.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

from .config import MAX_STEPS
from .tools import Tool

SYSTEM_PROMPT = """Tu es un assistant qui répond à des questions en français en t'appuyant sur des outils.

Règles :
- Pour tout calcul, même simple, utilise l'outil calculatrice : ne calcule jamais de tête.
- Pour une question sur les clients de l'opérateur télécom, interroge la base avec sql_schema puis sql_requete.
- Pour un fait (date, personne, lieu, entreprise, chiffre), cherche dans Wikipédia (wikipedia_recherche
  puis wikipedia_lire) au lieu de te fier à ta mémoire, et vérifie que l'article répond bien à la question.
- Si un calcul porte sur un fait (hauteur, date, population…), cherche d'abord ce fait avec les outils.
- Ta réponse doit reprendre ce que disent les résultats des outils, même s'ils contredisent ce que tu
  crois savoir : en cas de désaccord, ce sont les outils qui ont raison.
- Si un outil renvoie une erreur, corrige ton appel. N'invente jamais un résultat d'outil.
- Termine toujours par une dernière ligne de la forme « RÉPONSE : <réponse courte> ». Écris les nombres
  en chiffres avec un point comme séparateur décimal (exemple : RÉPONSE : 1234.56)."""

FINAL_NUDGE = ("Tu as atteint le nombre maximal d'étapes. Donne maintenant ta meilleure réponse avec les "
               "informations obtenues, en terminant par « RÉPONSE : … ».")


@dataclass
class Step:
    tool: str
    arguments: str
    output: str
    ok: bool
    latency_s: float


@dataclass
class AgentResult:
    question: str
    answer: str
    steps: list[Step] = field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    stop_reason: str = ""          # "réponse", "limite d'étapes"

    def to_dict(self) -> dict:
        return asdict(self)


class Agent:
    def __init__(self, client, tools: list[Tool], system_prompt: str = SYSTEM_PROMPT, max_steps: int = MAX_STEPS,
                 on_step=None):
        self.client, self.tools = client, {t.name: t for t in tools}
        self.system_prompt, self.max_steps, self.on_step = system_prompt, max_steps, on_step

    def run(self, question: str) -> AgentResult:
        t0 = time.perf_counter()
        res = AgentResult(question=question, answer="")
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": question}]
        schemas = [t.schema() for t in self.tools.values()] or None
        seen: dict[tuple[str, str], str] = {}
        for _ in range(self.max_steps):
            out = self.client.chat(messages, tools=schemas)
            self._count(res, out)
            if not out.tool_calls:
                res.answer, res.stop_reason = out.content.strip(), "réponse"
                break
            messages.append(out.as_message())
            for call in out.tool_calls:
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": self._execute(call, seen, res)})
        else:
            messages.append({"role": "user", "content": FINAL_NUDGE})
            out = self.client.chat(messages)
            self._count(res, out)
            res.answer, res.stop_reason = out.content.strip(), "limite d'étapes"
        res.latency_s = time.perf_counter() - t0
        return res

    def _execute(self, call: dict, seen: dict, res: AgentResult) -> str:
        t = time.perf_counter()
        key = (call["name"], _canonical(call["arguments"]))
        if key in seen:
            output, ok = ("Appel identique déjà effectué, résultat précédent :\n" + seen[key]), True
        elif call["name"] not in self.tools:
            output, ok = f"ERREUR : outil inconnu « {call['name']} ». Outils : {', '.join(self.tools)}", False
        else:
            output, ok = self.tools[call["name"]].run(call["arguments"])
            if ok:  # une erreur (réseau, limite de débit) doit pouvoir être retentée
                seen[key] = output
        step = Step(call["name"], call["arguments"], output, ok, round(time.perf_counter() - t, 3))
        res.steps.append(step)
        if self.on_step:
            self.on_step(step)
        return output

    @staticmethod
    def _count(res: AgentResult, out) -> None:
        res.llm_calls += 1
        res.prompt_tokens += out.prompt_tokens
        res.completion_tokens += out.completion_tokens


def _canonical(arguments: str) -> str:
    try:
        return json.dumps(json.loads(arguments), sort_keys=True, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return str(arguments)


def default_tools(offline_wiki: bool = False) -> list[Tool]:
    from .data import DESCRIPTIONS, ensure_db
    from .tools import SQLDatabase, WikipediaClient, calculator_tool, make_sql_tools, make_wikipedia_tools
    return ([calculator_tool] + make_sql_tools(SQLDatabase(ensure_db(), DESCRIPTIONS))
            + make_wikipedia_tools(WikipediaClient(offline=offline_wiki)))
