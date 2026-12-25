"""Per-skill step and budget limits, and when the controller is called."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sallm import Skill, SkillRegistry
from sallm.tools import builtin_tools
from tests.fakes import Model, durable_agent

CALC = "```run\ncalc -e '1+1'\n```"
SHORT = Skill(
    name="short",
    description="Short answers.",
    max_steps=1,
    budget_overrides={"max_output_tokens": 64, "recent_history_tokens": 300, "think": "false"},
)


def _kwargs_of_calls(monkeypatch):
    seen = []
    from sallm.turn import react_kwargs

    def spy(profile, *, max_tokens):
        seen.append((profile, max_tokens))
        return react_kwargs(profile, max_tokens=max_tokens)

    monkeypatch.setattr("sallm.turn.react_kwargs", spy)
    return seen


def test_a_skill_changes_steps_and_budgets_only_while_active(tmp_path, monkeypatch):
    seen = _kwargs_of_calls(monkeypatch)
    model = Model([CALC, "done", CALC, CALC, "two"])
    agent = durable_agent(
        tmp_path, skills=SkillRegistry([SHORT]), tools=builtin_tools("calc"), max_steps=5
    )
    with model.installed():
        short = agent.ask("add", pin_skill="short")
        assert short["stopped"] == "max_steps"
        assert {tokens for _, tokens in seen} == {64}
        assert seen[0][0].recent_history_tokens == 300 and seen[0][0].think is False
        seen.clear()
        agent.repo.pop_skill(agent.session_id)
        normal = agent.ask("add again")
    assert "stopped" not in normal
    assert {tokens for _, tokens in seen} == {agent.profile.max_output_tokens}


def test_overrides_stay_within_the_window_of_the_server(tmp_path):
    big = Skill(name="big", description="d", budget_overrides={"prompt_budget": 50_000})
    agent = durable_agent(tmp_path, skills=SkillRegistry([big]))
    agent._window = 8192
    agent.repo.push_skill(agent.session_id, "big")
    assert agent.turn_profile.prompt_budget + agent.turn_profile.max_output_tokens <= 8192


def test_mistakes_in_a_skill_are_errors():
    with pytest.raises(ValueError, match="cannot override"):
        Skill(name="x", description="", budget_overrides={"promt_budget": 1})
    with pytest.raises(ValueError, match="max_steps"):
        Skill(name="x", description="", max_steps=0)


def _controller_calls(tmp_path, model=None, **kwargs):
    asked = []

    def control(text):
        asked.append(text)
        return '{"goal":"a goal","action":"keep","skill":"converse","retrieval_query":""}'

    with (model or Model(control=control)).installed():
        result = durable_agent(tmp_path, **kwargs).ask("hello")
    return len(asked), result


def test_no_controller_call_when_there_is_nothing_to_decide(tmp_path):
    calls, result = _controller_calls(tmp_path)
    assert calls == 0
    assert result["goal"] == "" and result["warnings"] == []


@pytest.mark.parametrize(
    "options",
    [
        {"skills": SkillRegistry([SHORT])},
        {"retrieval_mode": "rewrite"},
        {"always_control": True},
    ],
)
def test_the_controller_is_called_when_it_decides_something(tmp_path, options):
    calls, result = _controller_calls(tmp_path, **options)
    assert calls == 1 and result["goal"] == "a goal"


def test_a_skill_only_a_host_can_pin_needs_no_controller(tmp_path):
    hidden = replace(SHORT, auto_select=False)
    assert _controller_calls(tmp_path, skills=SkillRegistry([hidden]))[0] == 0


def test_an_old_goal_does_not_stay_forever(tmp_path):
    agent = durable_agent(tmp_path)
    agent.repo.set_goal(agent.session_id, "from an earlier version")
    with Model().installed():
        assert agent.ask("hello")["goal"] == ""
