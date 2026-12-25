"""Without ``state_path`` the agent uses the same tool loop as with it."""

from __future__ import annotations

import sys

from sallm import Agent, CliTool
from tests.fakes import Model

FAIL = CliTool(name="fail", argv=[sys.executable, "-c", "import sys; sys.exit(3)"], summary="fails")
RUN = "```run\nfail --x a\n```"


def _agent(**kwargs):
    return Agent(tools=[FAIL], model="openai/fake", **kwargs)


def test_repeat_failures_are_refused():
    with Model([RUN, RUN, RUN, "gave up"]).installed():
        result = _agent().ask("go")
    seen = [c["observation"] for s in result["steps"] if s["kind"] == "action" for c in s["tool_calls"]]
    assert seen[2].startswith("Error: not run")


def test_soft_limit_applies():
    with Model([RUN, "done"]).installed():
        result = _agent(soft_max_steps=1).ask("go")
    assert any(s["kind"] == "nudge" and "hard stop is at 5" in s["raw"] for s in result["steps"])


def test_last_answer_has_no_tool_block():
    with Model([RUN, RUN, "Sorry.\n\n" + RUN]).installed():
        result = _agent(max_steps=2).ask("go")
    assert result["stopped"] == "max_steps"
    assert result["answer"] == "Sorry."


def test_turn_notes_and_identity_reach_the_model_for_one_turn():
    model = Model(["a", "b"])
    with model.installed():
        agent = _agent(identity="You are Bishop.")
        agent.ask("one", turn_notes="NOTE-1")
        agent.ask("two")
    first, second = (p[0]["content"] for p in model.chat_prompts)
    assert "You are Bishop." in first and "NOTE-1" in first
    assert "NOTE-1" not in second


def test_result_has_the_same_keys_as_a_durable_turn():
    with Model(["hi"]).installed():
        result = _agent().ask("hello")
    assert result["receipt"] is None and result["stack"] == [] and result["warnings"] == []
