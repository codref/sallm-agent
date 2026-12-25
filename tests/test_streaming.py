"""Streamed replies, progress events and cancelling while the model writes."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace as NS

import pytest

from sallm import Agent, TurnCancelled, TurnTimeout, limits
from sallm.llm import complete, set_usage_hook
from sallm.streaming import VisibleText, visible_length
from sallm.tools import builtin_tools
from tests.fakes import Model, durable_agent

RUN = "```run\necho hi\n```"


def _chunk(text=None, thought=None, finish=None, usage=None, calls=None):
    delta = NS(content=text, reasoning_content=thought, tool_calls=calls)
    return NS(choices=[NS(delta=delta, finish_reason=finish)], usage=usage)


USAGE = NS(prompt_tokens=11, completion_tokens=5, total_tokens=16)


class Server:
    """Stands in for ``litellm.completion``: streams scripted replies, in small pieces."""

    def __init__(self, *replies, size=3, delay=0.0):
        self.replies, self.size, self.delay = list(replies), size, delay
        self.calls: list[dict] = []
        self.sent = 0
        self.closed = threading.Event()

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return self._stream(reply)

    def _stream(self, reply):
        try:
            if isinstance(reply, list):
                for item in reply:
                    if isinstance(item, BaseException):
                        raise item
                    yield item
                return
            for i in range(0, len(reply), self.size):
                time.sleep(self.delay)
                self.sent += 1
                yield _chunk(reply[i : i + self.size])
            yield _chunk(finish="stop")
            yield NS(choices=[], usage=USAGE)
        finally:
            self.closed.set()


def _use(monkeypatch, server):
    monkeypatch.setattr("sallm.llm.completion", server)
    return server


def _agent(**kwargs):
    kwargs.setdefault("model", "ollama/m")
    return Agent(fit_window=False, tools=builtin_tools("echo"), **kwargs)


# --- what may be shown -------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply, shown",
    [
        ("Hello there.", "Hello there."),
        ("Let me look.\n\n```run\necho hi\n```", "Let me look."),
        ("```run\necho hi\n```", ""),
        ("Code:\n```python\nprint(1)\n```\ndone", "Code:\n```python\nprint(1)\n```\ndone"),
        ("ok <tool_call>\n<function=x></function></tool_call>", "ok"),
        ("ok<|tool_call>call:x{}<tool_call|>", "ok"),
        ("see\n```file a\nsecret\n```\n```run\nx @a\n```", "see"),
        ("a < b and `run` it, 1 <t> 2", "a < b and `run` it, 1 <t> 2"),
        ("  \n Hi", "Hi"),
    ],
)
@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_tool_calls_are_never_shown(reply, shown, size):
    seen = VisibleText()
    out = "".join(seen.add(reply[i : i + size]) for i in range(0, len(reply), size))
    assert out == shown


def test_text_is_held_back_only_while_it_could_become_a_call():
    assert visible_length("Hello `") == 5 and visible_length("Hello ``` ") == 9
    assert visible_length("Hello ```py") == 11 and visible_length("Hello <tool") == 5


# --- complete() --------------------------------------------------------------------------


def test_a_streamed_reply_looks_like_a_complete_one(monkeypatch):
    server = _use(
        monkeypatch,
        Server([_chunk(thought="hm"), _chunk("Hel"), _chunk("lo", finish="length"), NS(choices=[], usage=USAGE)]),
    )
    pieces, used = [], []
    set_usage_hook(used.append)
    try:
        out = complete("openai/m", [], on_delta=lambda *p: pieces.append(p))
    finally:
        set_usage_hook(None)
    assert (out["content"], out["reasoning"], out["finish_reason"]) == ("Hello", "hm", "length")
    assert out["usage"]["prompt_tokens"] == 11 and used[0]["usage"]["total_tokens"] == 16
    assert pieces == [("thinking", "hm"), ("text", "Hel"), ("text", "lo")]
    assert server.calls[0]["stream"] is True and "on_delta" not in server.calls[0]


def test_when_replies_are_streamed(monkeypatch):
    def streamed(model, in_turn=False, **kwargs):
        server = _use(monkeypatch, Server("ok"))
        if in_turn:
            with limits.active(limits.TurnLimit()):
                complete(model, [], **kwargs)
        else:
            complete(model, [], **kwargs)
        return bool(server.calls[0].get("stream"))

    assert not streamed("ollama/m") and streamed("ollama/m", in_turn=True)
    assert not streamed("openai/m", in_turn=True) and streamed("openai/m", stream=True)
    assert not streamed("ollama/m", in_turn=True, stream=False)


def test_native_tool_calls_are_put_together(monkeypatch):
    def part(index, name=None, arguments=None):
        return [NS(index=index, function=NS(name=name, arguments=arguments))]

    _use(
        monkeypatch,
        Server([
            _chunk(calls=part(0, "run", '{"comm')),
            _chunk(calls=part(0, None, 'ands": "echo hi"}')),
            _chunk(finish="tool_calls"),
        ]),
    )
    assert "echo hi" in complete("ollama/m", [], run_tool=True, stream=True)["content"]


def test_a_broken_stream_is_asked_again(monkeypatch):
    class APIConnectionError(Exception):
        pass

    monkeypatch.setattr("sallm.retry._BACKOFF", 0.01)
    _use(monkeypatch, Server([_chunk("Hel"), APIConnectionError()], "Hello"))
    pieces = []
    out = complete("openai/m", [], on_delta=lambda *p: pieces.append(p))
    assert out["content"] == "Hello"
    assert pieces[:2] == [("text", "Hel"), ("restart", "")]
    assert "".join(text for _, text in pieces[2:]) == "Hello"


# --- events of a turn --------------------------------------------------------------------


def test_events_of_a_turn_with_a_tool(monkeypatch, tmp_path):
    _use(monkeypatch, Server(f"Let me see.\n{RUN}", "It says hi."))
    events = []
    result = _agent().ask("go", on_event=events.append)
    kinds = [e["type"] for e in events if e["type"] != "text"]
    assert kinds == ["status", "discard", "tool_start", "tool_end", "status", "answer"]
    by_step = {n: "".join(e["text"] for e in events if e["type"] == "text" and e["step"] == n) for n in (1, 2)}
    assert by_step == {1: "Let me see.", 2: "It says hi."}
    end = next(e for e in events if e["type"] == "tool_end")
    assert (end["command"], end["returncode"], end["observation"]) == (["echo", "hi"], 0, "hi")
    assert events[-1]["text"] == result["answer"] == "It says hi."


def test_a_durable_turn_names_its_stages_and_answers_before_the_facts(tmp_path):
    model = Model(["hello"])
    with model.installed():
        agent = durable_agent(tmp_path, always_control=True)
        events = []
        agent.on_event = events.append
        agent.ask("hi")
    assert [e.get("stage", e["type"]) for e in events] == [
        "control", "memory", "model", "answer", "facts",
    ]


def test_a_failing_callback_costs_only_the_events():
    calls = []

    def broken(event):
        calls.append(event)
        raise ValueError("display")

    model = Model(["fine"])
    with model.installed():
        result = _agent().ask("go", on_event=broken)
    assert result["answer"] == "fine" and len(calls) == 1
    assert result["warnings"] == ["on_event: ValueError: display"]


def test_usage_goes_to_the_agent_that_made_the_call(monkeypatch):
    _use(monkeypatch, Server("a", "b", "c"))
    one, two, everywhere = [], [], []
    set_usage_hook(everywhere.append)
    try:
        _agent(on_usage=one.append).ask("x")
        _agent(on_usage=two.append).ask("x")
        _agent().ask("x")
    finally:
        set_usage_hook(None)
    assert (len(one), len(two), len(everywhere)) == (1, 1, 3)


# --- stopping ----------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["cancel", "timeout"])
def test_a_turn_stops_while_the_model_writes(monkeypatch, how):
    server = _use(monkeypatch, Server("word " * 2000, delay=0.02))
    agent = _agent()
    if how == "cancel":
        threading.Timer(0.3, agent.cancel).start()
    started = time.perf_counter()
    with pytest.raises(TurnCancelled if how == "cancel" else TurnTimeout):
        agent.ask("go", timeout=0.3 if how == "timeout" else None)
    assert time.perf_counter() - started < 1.5
    assert server.closed.wait(2)  # the request was ended too
    sent = server.sent
    time.sleep(0.1)
    assert server.sent == sent


def test_cancel_does_not_wait_for_a_silent_server(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr("sallm.llm.completion", lambda **_: release.wait(20))
    agent = _agent(model="openai/m")
    threading.Timer(0.2, agent.cancel).start()
    started = time.perf_counter()
    with pytest.raises(TurnCancelled):
        agent.ask("go")
    release.set()
    assert time.perf_counter() - started < 2


def test_import_does_not_load_litellm():
    import subprocess
    import sys

    code = (
        "import sys, os, sallm; assert 'litellm' not in sys.modules and 'openai' not in sys.modules;"
        "from sallm.lazy import load_litellm; load_litellm();"
        "assert os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] == 'True'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
