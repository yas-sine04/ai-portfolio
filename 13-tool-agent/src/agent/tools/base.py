"""Un outil = un nom, une description pour le modèle, un JSON Schema d'arguments et une fonction Python."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from ..config import TOOL_OUTPUT_CHARS


class ToolError(Exception):
    """Erreur attendue (argument invalide, requête refusée) : renvoyée au modèle pour qu'il se corrige."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., str]

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}

    def run(self, arguments: str | dict) -> tuple[str, bool]:
        """Exécute l'outil. Renvoie (texte pour le modèle, succès). Ne lève jamais d'exception."""
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
            if not isinstance(args, dict):
                raise ToolError("les arguments doivent être un objet JSON")
            required = self.parameters.get("required", [])
            missing = [k for k in required if k not in args]
            if missing:
                raise ToolError(f"argument(s) manquant(s) : {', '.join(missing)}")
            allowed = set(self.parameters.get("properties", {}))
            unknown = [k for k in args if k not in allowed]
            if unknown:
                raise ToolError(f"argument(s) inconnu(s) : {', '.join(unknown)}")
            out = str(self.func(**args))
        except json.JSONDecodeError as e:
            return f"ERREUR : arguments JSON invalides ({e.msg})", False
        except ToolError as e:
            return f"ERREUR : {e}", False
        except Exception as e:  # erreur inattendue : le modèle doit le savoir, l'agent ne doit pas planter
            return f"ERREUR ({type(e).__name__}) : {e}", False
        if len(out) > TOOL_OUTPUT_CHARS:
            out = out[:TOOL_OUTPUT_CHARS] + f"\n[… sortie tronquée à {TOOL_OUTPUT_CHARS} caractères]"
        return out, True
