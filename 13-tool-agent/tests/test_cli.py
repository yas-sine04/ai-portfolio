from agent import cli
from agent.tools import calculator_tool
from conftest import ScriptedClient, call, final, tool_reply


def test_cli_prints_trace_and_answer(monkeypatch, capsys):
    script = ScriptedClient([tool_reply(call("calculatrice", '{"expression": "48793 * 7219"}')),
                             final("RÉPONSE : 352236667")])
    monkeypatch.setattr(cli, "ChatClient", lambda: script)
    monkeypatch.setattr(cli, "default_tools", lambda offline_wiki=False: [calculator_tool])
    cli.main(["Combien", "font", "48793", "×", "7219", "?"])
    out = capsys.readouterr().out
    assert "calculatrice" in out and "352236667" in out and "1 appel(s) d'outils" in out
