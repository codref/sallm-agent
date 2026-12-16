"""Native <tool_call> markup left in a reply's text (Qwen XML / Hermes JSON) still runs as ```run."""

import json
from types import SimpleNamespace

from sallm import Agent
from sallm.models import ModelProfile
from sallm.tools import builtin_tools
from sallm.tools.runner import (
    has_tool_call_markup,
    normalize_tool_calls,
    parse_run_blocks,
    parse_tool_calls,
    strip_tool_call_markup,
)
from sallm.turn import strip_tool_fences

QWEN_XML = """<tool_call>
<function=browser_open>
<parameter=url>
https://chatgpt.com/codex/pricing/
</parameter>
<parameter=max-chars>
20000
</parameter>
</function>
</tool_call>"""


def test_qwen_xml_call_becomes_flags():
    assert parse_tool_calls(QWEN_XML) == [
        ["browser_open", "--url", "https://chatgpt.com/codex/pricing/", "--max-chars", "20000"]
    ]
    # parse_run_blocks falls back to the markup only when no ```run block is present.
    assert parse_run_blocks(QWEN_XML) == parse_tool_calls(QWEN_XML)
    assert parse_run_blocks("```run\necho hi\n```\n" + QWEN_XML) == [["echo", "hi"]]


def test_multiple_calls_cut_off_and_bare_function():
    text = (
        "Let me check.\n<tool_call>\n<function=calc>\n<parameter=expression>6*7</parameter>\n"
        "</function>\n</tool_call>\n<tool_call><function=echo><parameter=args>a b</parameter>"
    )
    assert parse_tool_calls(text) == [["calc", "--expression", "6*7"], ["echo", "a", "b"]]
    bare = "<function=note_read><parameter=path>Pawn/x.md</parameter></function>"
    assert parse_tool_calls(bare) == [["note_read", "--path", "Pawn/x.md"]]
    # A parameter missing its closing tag ends at the next one.
    unclosed = "<tool_call><function=f><parameter=a>1<parameter=b>2</function></tool_call>"
    assert parse_tool_calls(unclosed) == [["f", "--a", "1", "--b", "2"]]


def test_hermes_json_call():
    body = json.dumps({"name": "browser_read", "arguments": {"tab": 7, "interactive": True, "x": None}})
    assert parse_tool_calls(f"<tool_call>{body}</tool_call>") == [["browser_read", "--tab", "7", "--interactive"]]
    stringy = json.dumps({"name": "calc", "arguments": json.dumps({"expression": "2**8"})})
    assert parse_tool_calls(f"<tool_call>\n{stringy}\n</tool_call>") == [["calc", "--expression", "2**8"]]
    run = json.dumps({"name": "run", "arguments": {"commands": "echo a\ncalc -e '1+1'"}})
    assert parse_tool_calls(f"<tool_call>{run}</tool_call>") == [["echo", "a"], ["calc", "-e", "1+1"]]
    assert parse_tool_calls("<tool_call>{not json</tool_call>") == []


def test_normalize_and_strip():
    out = normalize_tool_calls("I'll open it.\n" + QWEN_XML)
    assert out == (
        "I'll open it.\n\n```run\n"
        "browser_open --url https://chatgpt.com/codex/pricing/ --max-chars 20000\n```"
    )
    assert normalize_tool_calls("plain") == "plain"
    assert normalize_tool_calls("```run\necho\n```") == "```run\necho\n```"
    assert has_tool_call_markup(QWEN_XML) and not has_tool_call_markup("no tools here")
    assert strip_tool_call_markup("Answer.\n" + QWEN_XML) == "Answer."
    assert strip_tool_fences("Answer.\n<tool_call>{\"name\": \"x\"") == "Answer."


def _resp(content):
    msg = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None)
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5, completion_tokens_details=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


def _agent():
    return Agent(
        model="openai/m",
        profile=ModelProfile(model="openai/m"),
        tools={"calc": builtin_tools(("calc",))["calc"]},
        max_steps=4,
    )


def test_agent_runs_a_qwen_style_call(monkeypatch):
    def fake(**kwargs):
        last = str(kwargs["messages"][-1]["content"])
        if "42" in last:
            return _resp("The answer is 42.")
        return _resp("<tool_call>\n<function=calc>\n<parameter=expression>\n6*7\n</parameter>\n</function>\n</tool_call>")

    monkeypatch.setattr("sallm.llm.completion", fake)
    result = _agent().ask("what is 6*7?")
    assert result["answer"] == "The answer is 42."
    action = next(s for s in result["steps"] if s["kind"] == "action")
    assert action["commands"] == [["calc", "--expression", "6*7"]]
    assert action["raw"].startswith("```run\n")  # the transcript keeps sallm's protocol


def test_agent_nudges_once_on_unparseable_markup(monkeypatch):
    replies = iter(["<tool_call>{broken", "<tool_call>{still broken"])
    monkeypatch.setattr("sallm.llm.completion", lambda **kw: _resp(next(replies)))
    result = _agent().ask("hi")
    kinds = [s["kind"] for s in result["steps"]]
    assert kinds == ["rejected", "final"]
    assert "<tool_call>" not in result["answer"] and result["answer"]


def _runner(replies, monkeypatch):
    """TurnRunner (the repo-backed loop hosts like Pawn use) over a stub agent."""
    from sallm.prompt import Prompt
    from sallm.turn import TurnRunner

    agent = SimpleNamespace(
        profile=ModelProfile(model="openai/m"),
        model="openai/m",
        api_base=None,
        trace=None,
        messages=[],
        max_steps=4,
        soft_max_steps=0,
        multi_step=False,
        prompt=Prompt(),
        repo=None,
        last_prompt=None,
        last_receipt=None,
    )
    queue = list(replies)
    monkeypatch.setattr(
        "sallm.turn.complete",
        lambda **kw: {"content": queue.pop(0) if queue else "done", "usage": {}},
    )
    runner = TurnRunner(agent)
    monkeypatch.setattr(runner, "_view", lambda: (list(agent.messages), None))
    return runner, agent


def test_turn_runner_runs_qwen_call_and_records_run_block(monkeypatch):
    call = "<tool_call><function=calc><parameter=expression>6*7</parameter></function></tool_call>"
    runner, agent = _runner([call, "The answer is 42."], monkeypatch)
    tools = {"calc": builtin_tools(("calc",))["calc"]}
    answer, steps, _, _ = runner.run_react(None, tools, {})
    action = next(s for s in steps if s["kind"] == "action")
    assert action["commands"] == [["calc", "--expression", "6*7"]] and "42" in action["observation"]
    assert agent.messages[0]["content"] == "```run\ncalc --expression '6*7'\n```"


def test_turn_runner_nudges_once_then_strips_markup(monkeypatch):
    runner, agent = _runner(["Sure.\n<tool_call>{broken", "<tool_call>{again"], monkeypatch)
    tools = {"calc": builtin_tools(("calc",))["calc"]}
    answer, steps, _, _ = runner.run_react(None, tools, {})
    assert [s["kind"] for s in steps] == ["rejected", "final"]
    assert "<tool_call>" not in answer and answer
    assert "```run" in agent.messages[1]["content"]  # the nudge shows the expected format


# What a model wrote in a Pawn voice turn: command lines, ``<tool_call>`` as closer too.
BARE_LINES = (
    "<tool_call>\nphone_places --help\n<tool_call>\n<tool_call>\nphone_events --since today\n"
    "<tool_call>\n</run>\n</tool_call>"
)


def test_bare_command_lines_in_tool_call():
    assert parse_tool_calls(BARE_LINES) == [
        ["phone_places", "--help"],
        ["phone_events", "--since", "today"],
    ]
    assert normalize_tool_calls(BARE_LINES) == (
        "```run\nphone_places --help\nphone_events --since today\n```"
    )
    # Prose inside the tags is not a command.
    assert parse_tool_calls("<tool_call>Let me look that up.</tool_call>") == []
    assert parse_tool_calls("<tool_call>\ncalc 1\nThen I answer.\n</tool_call>") == []
    assert strip_tool_fences(BARE_LINES) == ""


def test_turn_runner_without_tools_never_returns_markup(monkeypatch):
    from sallm.prompt import NO_TOOLS_NUDGE

    call = "<tool_call>\n<function=phone_places>\n</function>\n</tool_call>"
    runner, agent = _runner([call, "Non posso farlo senza accesso completo."], monkeypatch)
    answer, steps, _, _ = runner.run_react(None, {}, {})
    assert answer == "Non posso farlo senza accesso completo."
    assert [s["kind"] for s in steps] == ["rejected", "final"]
    assert agent.messages[1]["content"] == NO_TOOLS_NUDGE

    runner, _ = _runner([call, "```run\nphone_places\n```"], monkeypatch)
    answer, _, _, _ = runner.run_react(None, {}, {})
    assert "<tool_call>" not in answer and "```run" not in answer and answer


def test_no_tools_markup_keeps_prose_and_custom_fallback(monkeypatch):
    runner, agent = _runner(["Ecco.\n<tool_call>x", "Ecco.\n<tool_call>x"], monkeypatch)
    answer, _, _, _ = runner.run_react(None, {}, {})
    assert answer == "Ecco."
    runner, agent = _runner(["<tool_call>x", "<tool_call>x"], monkeypatch)
    agent.prompt.MALFORMED_TOOL_ANSWER = "Non ci sono riuscito."
    answer, _, _, _ = runner.run_react(None, {}, {})
    assert answer == "Non ci sono riuscito."
