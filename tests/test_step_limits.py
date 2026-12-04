"""Soft and hard step limits in the ReAct loop (mocked LLM, real calc tool)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from sallm.models import resolve_model_profile
from sallm.prompt import Prompt
from sallm.tools import builtin_tools
from sallm.turn import TurnRunner, strip_tool_fences

RUN = "```run\ncalc -e '1+1'\n```"


def _llm(content):
    return {
        "content": content,
        "reasoning": None,
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "elapsed_ms": 1.0,
    }


class _Trace:
    def __init__(self):
        self.limits = []
        self.nudges = []

    def step_limit(self, which, steps, limit):
        self.limits.append((which, steps, limit))

    def nudge(self, text):
        self.nudges.append(text)

    def __getattr__(self, name):  # llm, tool, rejected, ...
        return lambda *a, **k: None


def _agent(max_steps, soft=None):
    return SimpleNamespace(
        max_steps=max_steps,
        soft_max_steps=soft,
        multi_step=True,
        messages=[],
        prompt=Prompt(tools_text="calc: math"),
        profile=resolve_model_profile(),
        _last_hits=[],
        trace=_Trace(),
        repo=None,
        model="openai/m",
        api_base=None,
        last_prompt=None,
        last_receipt=None,
    )


def _run(agent, replies):
    queue = list(replies)

    def take(**kwargs):
        return _llm(queue.pop(0)) if queue else _llm(RUN)

    with patch("sallm.turn.complete", side_effect=take):
        return TurnRunner(agent).run_react(None, {"calc": builtin_tools(("calc",))["calc"]}, {})


def test_soft_limit_nudges_once_and_continues():
    agent = _agent(max_steps=10, soft=2)
    answer, steps, _, stopped = _run(agent, [RUN, RUN, RUN, "Done: 2."])
    assert stopped is None
    assert answer == "Done: 2."
    assert agent.trace.limits == [("soft", 2, 10)]
    soft = [m for m in agent.messages if "hard stop is at 10" in (m.get("content") or "")]
    assert len(soft) == 1
    assert sum(1 for s in steps if s["kind"] == "action") == 3


def test_hard_limit_runs_no_more_tools_and_strips_fences():
    agent = _agent(max_steps=3, soft=2)
    # Model keeps calling tools; its wrap-up still has a ```run block.
    answer, steps, _, stopped = _run(
        agent, [RUN, RUN, RUN, "I computed 2 three times.\n\n" + RUN]
    )
    assert stopped == "max_steps"
    assert "```" not in answer
    assert answer.startswith("I computed 2")
    assert sum(1 for s in steps if s["kind"] == "action") == 3
    assert [k for k, *_ in agent.trace.limits] == ["soft", "hard"]
    assert "Step limit reached (3 tool steps)" in agent.messages[-1]["content"]


def test_hard_limit_fallback_when_wrapup_is_only_a_tool_call():
    agent = _agent(max_steps=2)
    answer, _, _, stopped = _run(agent, [RUN, RUN, RUN])
    assert stopped == "max_steps"
    assert "2 tool steps" in answer
    assert agent.trace.limits == [("hard", 2, 2)]


def test_soft_limit_off_when_not_below_hard():
    agent = _agent(max_steps=2, soft=5)
    _run(agent, [RUN, "ok"])
    assert agent.trace.limits == []


def test_strip_tool_fences_handles_unclosed_block():
    assert strip_tool_fences("Partial.\n```run\ncalc -e 1") == "Partial."
    assert strip_tool_fences("```file note\nx\n```\nHi") == "Hi"
