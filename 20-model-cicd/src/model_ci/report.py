"""Rendu Markdown des rapports (résumé de job GitHub Actions et fichiers dans ci_out/)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import config


def table(checks: list[dict]) -> str:
    lines = ["| | Contrôle | Valeur | Condition |", "|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {'✅' if c['ok'] else '❌'} | {c['controle']} | {c['valeur']} | {c['condition']} |")
    return "\n".join(lines)


def write(name: str, payload: dict, markdown: str) -> None:
    config.OUT.mkdir(parents=True, exist_ok=True)
    (config.OUT / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    (config.OUT / f"{name}.md").write_text(markdown + "\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a") as f:
            f.write(markdown + "\n\n")
    print(markdown)


def gate_markdown(r: dict) -> str:
    head = f"### Porte de promotion : {'✅ candidat accepté' if r['ok'] else '❌ candidat refusé'}\n\n"
    head += (f"Candidat v{r['candidat']} contre champion "
             f"{'v' + str(r['champion']) if r['champion'] else '(aucun)'} sur {r['courses']:,} courses de "
             f"{r['mois']}. MAE candidat {r['mae_candidat']:.3f} min").replace(",", " ")
    if r.get("mae_champion") is not None:
        head += f", champion {r['mae_champion']:.3f} min"
    head += f", référence {r['mae_reference']:.3f} min.\n\n"
    return head + table(r["controles"])
