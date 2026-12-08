import math

import pytest

from agent.tools.base import ToolError
from agent.tools.calculator import calculator_tool, evaluate


@pytest.mark.parametrize("expr,expected", [
    ("48 793 × 7 219", 352236667), ("2^40", 2 ** 40), ("sqrt(7529536)", 2744.0), ("123456789 % 97", 39),
    ("15000 * 1.032 ** 17", 15000 * 1.032 ** 17), ("-(3 + 4) * 2", -14), ("round(2.675, 2)", round(2.675, 2)),
    ("max(3, 7, 5) - min(1, 2)", 6), (" 12 345 678 + 1 ", 12345679), ("log(e)", 1.0), ("pi * 2", 2 * math.pi), ("17 // 5", 3),
])
def test_evaluate(expr, expected):
    assert evaluate(expr) == pytest.approx(expected)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('ls')", "open('/etc/passwd')", "(1).__class__", "[1, 2]", "x + 1", "lambda: 1",
    "9 ** 9 ** 9", "'a' * 3", "True + 1", "1 +", "1" * 400, "getattr(1, 'real')",
])
def test_rejects_unsafe_or_invalid(expr):
    with pytest.raises(ToolError):
        evaluate(expr)


def test_tool_output_and_errors():
    out, ok = calculator_tool.run('{"expression": "249.90 / 1.2"}')
    assert ok and out.endswith("= 208.25")
    out, ok = calculator_tool.run('{"expression": "1 / 0"}')
    assert not ok and out.startswith("ERREUR")
    out, ok = calculator_tool.run('{"expr": "1"}')
    assert not ok and "manquant" in out
    out, ok = calculator_tool.run("pas du json")
    assert not ok and "JSON" in out
