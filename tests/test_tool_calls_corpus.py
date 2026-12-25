"""Replies real models wrote (Bonsai-2/Qwen3.5 on Ollama, Pawn voice turns) read by read_calls."""

import json
from pathlib import Path

import pytest

from sallm.tools.calls import read_calls
from sallm.turn import strip_tool_fences

CASES = json.loads((Path(__file__).parent / "fixtures" / "tool_calls.json").read_text())
TOOLS = ["browser_open", "browser_close", "pulse_mark", "pulse_feed", "calc", "phone_places", "note_write"]
MARKUP = ("<tool_call>", "</tool_call>", "<function=", "</function>", "```run", "<|", "|>")


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_corpus(case):
    reading = read_calls(case["text"], TOOLS)
    assert reading.commands == case["commands"]
    assert reading.answer == case["answer"]
    assert not any(tag in reading.answer for tag in MARKUP)
    assert strip_tool_fences(case["text"]) == case["answer"]
    assert [name for name, _ in reading.unknown] == case.get("unknown", [])
    assert reading.repaired is (not case.get("clean", False))
    # The canonical form reads back to the same commands and is stable.
    again = read_calls(reading.canonical(), TOOLS)
    assert again.commands == reading.commands and not again.repaired
    assert again.canonical() == reading.canonical()


def test_unknown_tool_suggestions():
    reading = read_calls("```run\nbrowser_opn --url x\n```", TOOLS)
    assert reading.unknown == [("browser_opn", ["browser_open", "browser_close"])]


def test_gemma_tokens_that_hold_no_call():
    for text in ("<|tool_call>", "<|tool_call>call:calc{expression:<|\"|>2*"):
        reading = read_calls(text, TOOLS)
        assert reading.commands == [] and reading.answer == "" and reading.repaired
    # A payload and ordinary text with similar signs stay as they are.
    payload = "```file n\n<|tool_call>call:calc{}\n```"
    assert read_calls(payload).prose == payload and not read_calls(payload).has_markup
    assert read_calls("a <| b |> c").answer == "a <| b |> c"


# ── Turn loop and history ─────────────────────────────────────────────────


def _runner(replies, monkeypatch):
    from types import SimpleNamespace

    from sallm.models import ModelProfile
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


def _calc():
    from sallm.tools import builtin_tools

    return {"calc": builtin_tools(("calc",))["calc"]}


def test_fence_closed_by_qwen_tags_runs_and_is_recorded_canonical(monkeypatch):
    reply = "Checking.\n\n```run\ncalc -e '6*7'\n</function>\n</tool_call>"
    runner, agent = _runner([reply, "It is 42."], monkeypatch)
    answer, steps, _, _ = runner.run_react(None, _calc(), {})
    assert answer == "It is 42."
    action = next(s for s in steps if s["kind"] == "action")
    assert action["commands"] == [["calc", "-e", "6*7"]] and "42" in action["observation"]
    assert agent.messages[0]["content"] == "Checking.\n\n```run\ncalc -e '6*7'\n```"


def test_unreadable_call_gets_described_nudge_and_no_broken_example(monkeypatch):
    runner, agent = _runner(["<tool_call>{broken", "Plain answer."], monkeypatch)
    answer, steps, _, _ = runner.run_react(None, _calc(), {})
    assert answer == "Plain answer."
    assert agent.messages[0]["content"] == "(tool call could not be read)"
    nudge = agent.messages[1]["content"]
    assert nudge.startswith("Your reply had a JSON tool call, but no command") and "```run" in nudge


def test_leaked_markup_never_reaches_the_answer(monkeypatch):
    # No closing fence, an unknown tool: the runner reports it, the model then answers.
    runner, _ = _runner(["```run\nnot_a_tool --x 1\n</function>\n</tool_call>", "Sorry."], monkeypatch)
    answer, steps, _, _ = runner.run_react(None, _calc(), {})
    action = next(s for s in steps if s["kind"] == "action")
    assert "unknown tool 'not_a_tool'" in action["observation"]
    assert answer == "Sorry."


def test_history_is_cleaned_when_the_prompt_is_built():
    from sallm.models import ModelProfile
    from sallm.prompt import Prompt
    from sallm.receipt import compile_prompt_messages

    leaked = "Reading it.\n\n```run\ncalc -e 1\n</function>\n</tool_call>"
    clean_call = "```run\ncalc -e 2\n```"
    history = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": leaked},  # stored as a final answer
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "Again.\n```run\ncalc -e 3\n</tool_call>"},
        {"role": "user", "content": "Tool results:\n$ calc -e 3\n3"},
        {"role": "assistant", "content": clean_call},
        {"role": "user", "content": "Tool results:\n$ calc -e 2\n2"},
        {"role": "user", "content": "q3"},
    ]
    messages, _ = compile_prompt_messages(
        profile=ModelProfile(model="openai/m"), prompt=Prompt(), recent_messages=history, hits=[]
    )
    texts = [m["content"] for m in messages if m["role"] == "assistant"]
    assert texts == ["Reading it.", "Again.\n\n```run\ncalc -e 3\n```", clean_call]
