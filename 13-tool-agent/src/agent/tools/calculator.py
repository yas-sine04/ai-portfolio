"""Calculatrice sûre : l'expression est analysée en arbre syntaxique Python et seuls les nombres,
les opérateurs arithmétiques et une liste blanche de fonctions sont évalués. Jamais d'`eval`."""
from __future__ import annotations

import ast
import re
import math
import operator

from .base import Tool, ToolError

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp, "abs": abs,
          "round": round, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil}
_CONSTS = {"pi": math.pi, "e": math.e}
MAX_EXPONENT = 1000
MAX_LEN = 300


def evaluate(expression: str) -> float | int:
    if len(expression) > MAX_LEN:
        raise ToolError(f"expression trop longue (> {MAX_LEN} caractères)")
    expr = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)", "", expr)   # séparateur de milliers : 48 793
    expr = expr.replace("\u00a0", " ").replace("\u202f", " ").strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise ToolError("expression invalide : utilisez des nombres avec un point décimal, + - * / ** % // ( ) "
                        f"et les fonctions {', '.join(sorted(_FUNCS))}") from None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
                raise ToolError(f"exposant trop grand (> {MAX_EXPONENT})")
            try:
                return _BINOPS[type(node.op)](left, right)
            except ZeroDivisionError:
                raise ToolError("division par zéro") from None
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            return _UNOPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ToolError(f"élément non autorisé : {ast.unparse(node)[:40]}")

    return ev(tree)


def _calculate(expression: str) -> str:
    value = evaluate(expression)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return f"{expression} = {value!r}" if not isinstance(value, float) else f"{expression} = {value:.10g}"


calculator_tool = Tool(
    name="calculatrice",
    description=("Calcule une expression arithmétique exacte. À utiliser pour TOUT calcul, même simple. "
                 "Syntaxe Python : + - * / ** (puissance) % (modulo) // ( ), point décimal, fonctions "
                 "sqrt, log, log10, exp, abs, round, min, max, floor, ceil ; constantes pi et e. "
                 "Exemple : 15000 * 1.032 ** 17"),
    parameters={"type": "object",
                "properties": {"expression": {"type": "string", "description": "expression à calculer"}},
                "required": ["expression"]},
    func=_calculate,
)
