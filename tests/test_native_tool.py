"""ModelProfile.native_run_tool: ReAct calls offer a native `run` function and its calls become ```run blocks."""

import json
from types import SimpleNamespace

import pytest

from sallm import Agent, CompiledProfile
from sallm.llm import complete
from sallm.models import ModelProfile, react_kwargs
from sallm.tools import builtin_tools
from sallm.tools.native import RUN_TOOL, fold_run_calls
from sallm.tools.runner import parse_run_blocks


def _call(name, arguments):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def _resp(content, calls=None):
    msg = SimpleNamespace(content=content, tool_calls=calls, reasoning_content=None)
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5, completion_tokens_details=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if calls else "stop")], usage=usage
    )


def test_fold_run_calls_builds_one_run_block():
    calls = [
        _call("run", json.dumps({"commands": 'calc -e "6*7"\n\necho hi '})),
        _call("run", json.dumps({"commands": ["echo a", "echo b"]})),
        {"function": {"name": "echo", "arguments": json.dumps({"args": "x"})}},
        _call("run", "echo raw"),
    ]
    text = fold_run_calls("Working on it.", calls)
    assert text == 'Working on it.\n\n```run\ncalc -e "6*7"\necho hi \necho a\necho b\necho x\necho raw\n```'
    assert parse_run_blocks(text)[0] == ["calc", "-e", "6*7"]
    assert fold_run_calls("plain answer", None) == "plain answer"
    assert fold_run_calls("", [_call("run", json.dumps({"commands": ""}))]) == ""


def test_complete_offers_the_tool_only_when_asked(monkeypatch):
    seen = []

    def fake(**kwargs):
        seen.append(kwargs)
        if kwargs.get("tools") == [RUN_TOOL]:
            return _resp("", [_call("run", json.dumps({"commands": "echo hi"}))])
        return _resp("text")

    monkeypatch.setattr("sallm.llm.completion", fake)
    out = complete(model="openai/m", messages=[{"role": "user", "content": "q"}], run_tool=True)
    assert out["content"] == "```run\necho hi\n```" and seen[-1]["tools"] == [RUN_TOOL]
    assert "run_tool" not in seen[-1]

    assert complete(model="openai/m", messages=[], max_tokens=5)["content"] == "text"
    assert "tools" not in seen[-1]

    own = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    complete(model="openai/m", messages=[], run_tool=True, tools=own)
    assert seen[-1]["tools"] == own  # a caller's own tools win


def test_run_tool_only_on_react_steps():
    on = ModelProfile(native_run_tool=True)
    assert react_kwargs(on, max_tokens=9) == {"max_tokens": 9, "run_tool": True}
    assert "run_tool" not in on.complete_kwargs(max_tokens=9)  # control / extraction / captions
    assert "run_tool" not in react_kwargs(ModelProfile(), max_tokens=9)


def test_subclass_with_the_old_complete_kwargs_signature_still_works():
    """Hosts subclass ModelProfile and override complete_kwargs(max_tokens, json_mode) only."""
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class HostProfile(ModelProfile):
        def complete_kwargs(self, *, max_tokens: int, json_mode: bool = False) -> dict:
            return {**super().complete_kwargs(max_tokens=max_tokens, json_mode=json_mode), "host": 1}

    assert react_kwargs(HostProfile(native_run_tool=True), max_tokens=3) == {"max_tokens": 3, "host": 1,
                                                                              "run_tool": True}


def _compiled(budgets):
    return CompiledProfile(target_model="m", instructions={}, demonstrations={}, budgets=budgets, metadata={})


def test_compiled_profile_budget_sets_it():
    assert _compiled({"native_run_tool": True}).apply_budgets(ModelProfile()).native_run_tool is True
    assert _compiled({}).apply_budgets(ModelProfile()).native_run_tool is False
    with pytest.raises(ValueError, match="native_run_tool"):
        _compiled({"native_run_tool": "yes"}).apply_budgets(ModelProfile())


def test_agent_runs_a_tool_called_natively(monkeypatch):
    """End to end: the model only ever answers with a native call or plain text; the tool still runs."""
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        last = kwargs["messages"][-1]["content"]
        if "42" in str(last):  # the calc output is back: answer
            return _resp("The answer is 42.")
        assert kwargs.get("tools") == [RUN_TOOL]
        return _resp("", [_call("run", json.dumps({"commands": 'calc --expression "6*7"'}))])

    monkeypatch.setattr("sallm.llm.completion", fake)
    profile = ModelProfile(model="openai/m", native_run_tool=True)
    agent = Agent(model="openai/m", profile=profile, tools={"calc": builtin_tools(("calc",))["calc"]}, max_steps=3)
    result = agent.ask("what is 6*7?")
    assert result["answer"] == "The answer is 42."
    actions = [s for s in result["steps"] if s["kind"] == "action"]
    assert actions and actions[0]["commands"] == [["calc", "--expression", "6*7"]]
    assert "42" in actions[0]["observation"]
