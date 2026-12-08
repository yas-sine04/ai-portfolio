import json

from agent.agent import Agent, FINAL_NUDGE
from agent.tools import calculator_tool
from agent.tools.base import Tool
from conftest import ScriptedClient, call, final, tool_reply


def test_tool_loop_feeds_results_back():
    client = ScriptedClient([tool_reply(call("calculatrice", '{"expression": "6 * 7"}')),
                             final("C'est 42.\nRÉPONSE : 42")])
    res = Agent(client, [calculator_tool]).run("6 fois 7 ?")
    assert res.answer.endswith("RÉPONSE : 42") and res.stop_reason == "réponse"
    assert [s.tool for s in res.steps] == ["calculatrice"] and res.steps[0].ok
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1" and "= 42" in tool_msg["content"]
    assert client.calls[1]["messages"][-2]["tool_calls"][0]["function"]["name"] == "calculatrice"
    assert res.llm_calls == 2 and res.prompt_tokens == 20


def test_errors_are_returned_not_raised():
    client = ScriptedClient([tool_reply(call("inconnu", "{}"), call("calculatrice", "{bad json", id="c2")),
                             final("RÉPONSE : ?")])
    res = Agent(client, [calculator_tool]).run("q")
    assert [s.ok for s in res.steps] == [False, False]
    contents = [m["content"] for m in client.calls[1]["messages"] if m["role"] == "tool"]
    assert "outil inconnu" in contents[0] and "JSON" in contents[1]


def test_duplicate_calls_not_reexecuted_but_failures_retried():
    n = {"ok": 0, "fail": 0}

    def flaky(x):
        if x == "fail" and n["fail"] == 0:
            n["fail"] += 1
            raise RuntimeError("réseau")
        n["ok"] += 1
        return "résultat"

    tool = Tool("t", "d", {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}, flaky)
    args_a, args_a2 = json.dumps({"x": "a"}), '{ "x" : "a" }'
    client = ScriptedClient([tool_reply(call("t", args_a)), tool_reply(call("t", args_a2)),
                             tool_reply(call("t", '{"x": "fail"}')), tool_reply(call("t", '{"x": "fail"}')),
                             final("RÉPONSE : ok")])
    res = Agent(client, [tool]).run("q")
    assert n["ok"] == 2                                      # "a" une fois, "fail" au 2e essai
    assert res.steps[1].output.startswith("Appel identique")
    assert [s.ok for s in res.steps] == [True, True, False, True]


def test_step_limit_forces_final_answer_without_tools():
    loop = [tool_reply(call("calculatrice", json.dumps({"expression": f"{i} + 1"}))) for i in range(3)]
    client = ScriptedClient(loop + [final("RÉPONSE : 3")])
    res = Agent(client, [calculator_tool], max_steps=3).run("q")
    assert res.stop_reason == "limite d'étapes" and res.answer == "RÉPONSE : 3"
    assert client.calls[-1]["tools"] is None and client.calls[-1]["messages"][-1]["content"] == FINAL_NUDGE


def test_no_tools_mode():
    client = ScriptedClient([final("RÉPONSE : 1889")])
    res = Agent(client, []).run("q")
    assert client.calls[0]["tools"] is None and res.steps == []
