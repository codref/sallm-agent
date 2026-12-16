"""sallm.llm.set_usage_hook: one event per call, never breaks the call."""

from types import SimpleNamespace

import pytest

from sallm import llm


def _response(content="hi"):
    usage = SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18)
    msg = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


@pytest.fixture(autouse=True)
def _no_hook():
    yield
    llm.set_usage_hook(None)


def test_hook_gets_usage(monkeypatch):
    events = []
    llm.set_usage_hook(events.append)
    monkeypatch.setattr(llm, "completion", lambda **_kw: _response())
    out = llm.complete(model="openai/x", messages=[{"role": "user", "content": "q"}], api_base="http://h/v1")
    assert out["content"] == "hi"
    assert len(events) == 1
    ev = events[0]
    assert ev["ok"] is True and ev["error"] is None
    assert ev["model"] == "openai/x"
    assert ev["usage"]["prompt_tokens"] == 11
    assert ev["usage"]["completion_tokens"] == 7
    assert ev["elapsed_ms"] >= 0


def test_hook_reports_errors(monkeypatch):
    events = []
    llm.set_usage_hook(events.append)

    def boom(**_kw):
        raise TimeoutError("slow")

    monkeypatch.setattr(llm, "completion", boom)
    with pytest.raises(TimeoutError):
        llm.complete(model="openai/x", messages=[], api_base="http://h/v1")
    assert events and events[0]["ok"] is False and events[0]["error"] == "TimeoutError"


def test_hook_failure_is_swallowed(monkeypatch):
    def bad(_ev):
        raise RuntimeError("observer broke")

    llm.set_usage_hook(bad)
    monkeypatch.setattr(llm, "completion", lambda **_kw: _response("ok"))
    assert llm.complete(model="openai/x", messages=[], api_base="http://h/v1")["content"] == "ok"
