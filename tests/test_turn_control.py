"""The host can approve tool calls, stop a turn and close the agent."""

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sallm import Agent, CliTool, TurnCancelled, TurnStopped, TurnTimeout
from sallm import limits
from sallm.prompt import STOPPED_TURN_TEXT
from sallm.retry import call_with_retries
from tests.fakes import Embedder, Model, durable_agent
from tests.test_memory_vector import InMemoryVectorStore

RUN = "```run\n{}\n```"
FACT = '{"facts":[{"text":"The user has a tent.","source_message_ids":[1]}]}'


def _say(name="say") -> CliTool:
    code = "import sys; open(sys.argv[1], 'a').write('x'); print('ran', *sys.argv[2:])"
    return CliTool(name=name, argv=[sys.executable, "-c", code])


def _sleeper() -> CliTool:
    return CliTool(name="nap", argv=[sys.executable, "-c", "import time; time.sleep(30)"])


def _agent(**kwargs) -> Agent:
    return Agent(model="openai/fake", fit_window=False, **kwargs)


def _results(result) -> list[dict]:
    return [c for s in result["steps"] for c in s.get("tool_calls") or []]


# --- approval ----------------------------------------------------------------------------


def test_an_allowed_call_runs_and_the_check_sees_all_of_it(tmp_path):
    seen = []
    log = tmp_path / "log"
    model = Model([RUN.format(f"say {log} 'two words'"), "done"])
    tool = _say()
    with model.installed():
        agent = _agent(tools=[tool], before_tool=lambda call: seen.append(call) or True)
        result = agent.ask("go")
    [call] = seen
    assert (call.name, call.args, call.tool) == ("say", [str(log), "two words"], tool)
    assert call.session_id == "default"
    [ran] = _results(result)
    assert ran["observation"] == "ran two words" and ran["refused"] is False
    assert result["warnings"] == []


@pytest.mark.parametrize("verdict, reason", [(False, "."), ("only on\nMondays", " (only on Mondays).")])
def test_a_refused_call_does_not_run_and_is_asked_about_once(tmp_path, verdict, reason):
    asked = []
    log = tmp_path / "log"
    call = RUN.format(f"say {log}")
    model = Model([call, call, call, "I was not allowed to."])
    with model.installed():
        agent = _agent(tools=[_say()], before_tool=lambda c: asked.append(c) or verdict)
        result = agent.ask("go")
        assert result["answer"] == "I was not allowed to." and len(asked) == 1
        assert not log.exists()
        assert all(c["refused"] and c["returncode"] == -1 for c in _results(result))
        assert f"This call was not allowed{reason}" in model.chat_prompts[1][-1]["content"]
        # The next turn asks again.
        model.answers = [call, "no"]
        agent.ask("again")
    assert len(asked) == 2


def test_a_call_can_be_replaced(tmp_path):
    log = tmp_path / "log"
    model = Model([RUN.format(f"say {log} secret"), "done"])
    with model.installed():
        agent = _agent(tools=[_say()], before_tool=lambda c: ["say", c.args[0], "public"])
        [ran] = _results(agent.ask("go"))
    assert ran["observation"] == "ran public" and ran["action_input"].endswith("public")


@pytest.mark.parametrize("bad", [None, [], [1], 1, ValueError("oops")])
def test_a_broken_check_refuses_and_warns(tmp_path, bad):
    def check(call):
        if isinstance(bad, Exception):
            raise bad
        return bad

    log = tmp_path / "log"
    model = Model([RUN.format(f"say {log}"), "done"])
    with model.installed():
        result = _agent(tools=[_say()], before_tool=check).ask("go")
    assert not log.exists() and _results(result)[0]["refused"]
    [warning] = result["warnings"]
    assert warning.startswith("before_tool: say not run")


def test_all_calls_are_checked_before_the_first_runs(tmp_path):
    log = tmp_path / "log"
    existed = []

    def check(call):
        existed.append(log.exists())
        return "b" not in call.args

    model = Model([RUN.format(f"say {log} a\nsay {log} b\nnope\nsay {log} c"), "done"])
    with model.installed():
        ran = _results(_agent(tools=[_say()], before_tool=check).ask("go"))
    assert existed == [False] * 3  # an unknown tool is not asked about
    assert [c["refused"] for c in ran] == [False, True, False, False]
    assert "unknown tool" in ran[2]["observation"] and log.read_text() == "xx"


def test_the_check_can_read_a_file_payload():
    read = []
    model = Model(["```file note\nhello\n```\n" + RUN.format("say @note"), "done"])

    def check(call):
        read.append(open(call.args[0]).read())
        return False

    with model.installed():
        _agent(tools=[_say()], before_tool=check).ask("go")
    assert read[0].strip() == "hello"


# --- cancelling and the time limit -------------------------------------------------------


def _cancel_soon(agent, seconds=0.3):
    out = []
    timer = threading.Timer(seconds, lambda: out.append(agent.cancel()))
    timer.start()
    return timer, out


def test_cancel_kills_a_running_tool_and_keeps_the_step(tmp_path):
    model = Model([RUN.format("nap\nnap"), "never"])
    with model.installed():
        agent = durable_agent(tmp_path, tools=[_sleeper()])
        timer, out = _cancel_soon(agent)
        started = time.perf_counter()
        with pytest.raises(TurnCancelled):
            agent.ask("go")
        timer.join()
        assert time.perf_counter() - started < 5 and out == [True]
        assert agent.cancel() is False
        stored = [m.content for m in agent.repo.list_messages("s")]
        assert "exit -9" in stored[-2] and stored[-1] == STOPPED_TURN_TEXT
        # The agent goes on, and what the user said is still read for facts.
        model.answers = ["fine"]
        assert agent.ask("and now?")["answer"] == "fine"
        assert "go" in model.extract_prompts[-1]


def test_cancel_during_a_model_call_drops_its_reply():
    agent = _agent()

    def slow(**kwargs):
        agent.cancel()
        return Model(["too late"])(**kwargs)

    with patch("sallm.turn.complete", slow), pytest.raises(TurnCancelled):
        agent.ask("go")
    assert agent.messages[-1]["content"] == STOPPED_TURN_TEXT


@pytest.mark.parametrize("on_agent", [True, False])
def test_the_time_limit_ends_a_tool_and_the_turn(on_agent):
    model = Model([RUN.format("nap"), "never"])
    with model.installed():
        agent = _agent(tools=[_sleeper()], turn_timeout=0.5 if on_agent else 60)
        started = time.perf_counter()
        with pytest.raises(TurnTimeout, match="longer than 0.5 s") as caught:
            agent.ask("go", timeout=None if on_agent else 0.5)
    assert time.perf_counter() - started < 5
    assert isinstance(caught.value, (TurnStopped, TimeoutError)) and len(model.chat_prompts) == 1


def test_waiting_for_approval_does_not_use_up_the_time(tmp_path):
    model = Model([RUN.format(f"say {tmp_path / 'log'}"), "done"])
    with model.installed():
        agent = _agent(tools=[_say()], before_tool=lambda c: time.sleep(1.2) or True)
        assert agent.ask("go", timeout=1.0)["answer"] == "done"


def test_an_answer_survives_a_stop_during_the_follow_up_work(tmp_path):
    model = Model(["the answer", "next"])

    def interrupted(text):
        limits.current().cancel()
        limits.current().check()

    model.facts = interrupted
    with model.installed():
        agent = durable_agent(tmp_path)
        result = agent.ask("I have a tent.")
        assert result["answer"] == "the answer"
        assert result["warnings"] == ["memory: left for a later turn, the turn was cancelled"]
        assert agent.extracts.pending_count() == 1
        model.facts = FACT
        assert agent.ask("ok")["warnings"] == []
        assert agent.extracts.pending_count() == 0
        assert "I have a tent." in model.extract_prompts[-1]


def test_a_stop_while_indexing_keeps_text_and_extraction(tmp_path):
    class Stopping(Embedder):
        stop = False

        def embed(self, text):
            if self.stop:
                limits.current().cancel()
                limits.current().check()
            return super().embed(text)

    embedder = Stopping()
    model = Model(["the answer", "next"])
    with model.installed():
        agent = durable_agent(tmp_path, embedder=embedder)
        original = agent._store_answer
        agent._store_answer = lambda text: (original(text), setattr(embedder, "stop", True))
        assert agent.ask("I have a tent.")["answer"] == "the answer"
        assert agent.extracts.pending_count() == 1
        embedder.stop = False
        agent._store_answer = original
        agent.ask("Is it packed already, what do you think?")
        assert agent.extracts.pending_count() == 0
        assert not agent.repo.unindexed_chunks("s")


def test_requests_get_the_time_that_is_left():
    seen = []

    def completion(**kwargs):
        seen.append(kwargs["timeout"])
        if len(seen) == 1:
            message = SimpleNamespace(content="hi", reasoning_content=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
            )
        time.sleep(kwargs["timeout"])
        raise TimeoutError("slow server")

    with patch("sallm.llm.completion", completion):
        agent = _agent()
        assert agent.ask("one")["answer"] == "hi"
        with pytest.raises(TurnTimeout) as caught:
            agent.ask("two", timeout=0.3)
    assert seen[0] == 600 and seen[1] < 0.5
    assert isinstance(caught.value.__cause__, TimeoutError)


def test_waiting_for_a_retry_ends_with_the_turn():
    class APIConnectionError(Exception):
        response = SimpleNamespace(headers={"retry-after": "20"})

    def refuse():
        raise APIConnectionError

    limit = limits.TurnLimit(0.2)
    started = time.perf_counter()
    with limits.active(limit), pytest.raises(limits.StopTurn):
        call_with_retries(refuse)
    assert time.perf_counter() - started < 3


def test_only_one_turn_at_a_time_and_a_sensible_limit(tmp_path):
    model = Model([RUN.format("say x"), "done"])
    with model.installed():
        agent = _agent(tools=[_say()])
        problems = []

        def check(call):
            for action in (lambda: agent.ask("nested"), agent.close):
                try:
                    action()
                except RuntimeError as exc:
                    problems.append(str(exc))
            return False

        agent.before_tool = check
        assert agent.ask("go")["answer"] == "done"
        assert len(problems) == 2
        with pytest.raises(ValueError, match="above 0"):
            agent.ask("go", timeout=0)


# --- closing -----------------------------------------------------------------------------


def test_close_releases_the_files_and_loses_nothing(tmp_path):
    model = Model(["hello"])
    with model.installed():
        with durable_agent(tmp_path, extract_mode="queue") as agent:
            agent.ask("I have a tent.")
        assert agent.repo.db.is_closed()
        agent.close()
        for action in (
            lambda: agent.ask("x"),
            lambda: agent.remember("x"),
            agent.drain_extracts,
            agent.clear,
        ):
            with pytest.raises(RuntimeError, match="closed"):
                action()
        again = durable_agent(tmp_path, extract_mode="queue")
        assert again.extracts.pending_count() == 1 and len(again.messages) == 3


def test_close_leaves_the_hosts_vector_store_open(tmp_path):
    class Store(InMemoryVectorStore):
        closed = False

        def close(self):
            self.closed = True

    store = Store(8)
    durable_agent(tmp_path, store=store).close()
    assert store.closed is False
    with _agent() as agent:
        pass
    with pytest.raises(RuntimeError, match="closed"):
        agent.ask("x")


# --- the terminal ------------------------------------------------------------------------


def _chat(model, *args, typed="hi\n"):
    from typer.testing import CliRunner

    from sallm.cli.chat import app

    with model.installed():
        return CliRunner().invoke(
            app, ["chat", "-m", "openai/fake", "--tools", "echo", *args], input=typed
        )


@pytest.mark.parametrize(
    "typed, ran, reason",
    [("y", True, ""), ("a", True, ""), ("n", False, ""), ("", False, ""), ("use calc", False, "(use calc)")],
)
def test_chat_asks_before_a_tool(typed, ran, reason):
    call = RUN.format("echo one two")
    model = Model([call, call, "done"])
    out = _chat(model, "--approve", typed=f"hi\n{typed}\n{typed}\n/quit\n")
    assert out.exit_code == 0 and "run? echo one two" in out.output
    first = model.chat_prompts[1][-1]["content"]
    assert ("not allowed" in first) is not ran and reason in first
    # "always" and a refusal hold for the same call; "yes" is for one call.
    assert out.output.count("run? ") == (2 if typed == "y" else 1)


def test_chat_shows_hidden_characters_and_payloads(tmp_path):
    from io import StringIO

    from rich.console import Console

    from sallm import ToolCall
    from sallm.cli.approve import TerminalApproval

    payload = tmp_path / "sallm-file-1.md"
    payload.write_text("line one\nrm\x1b[2K [bold]x[/bold]" + "y" * 3000)
    out = StringIO()
    ask = TerminalApproval(Console(file=out, width=5000))
    ask.console.input = lambda *_: "n"
    assert ask(ToolCall("sh", ["ls\x1b[1A\rrm", str(payload)])) is False
    shown = out.getvalue()
    assert "\x1b" not in shown and "\\x1b[1A\\rrm" in shown
    assert "line one\nrm\\x1b[2K [bold]x[/bold]" in shown and "more characters" in shown
    assert TerminalApproval(Console(file=out), only={"other"})(ToolCall("sh")) is True


def test_chat_goes_on_after_ctrl_c_and_a_time_limit():
    model = Model([KeyboardInterrupt(), "second answer"])
    out = _chat(model, typed="one\ntwo\n/quit\n")
    assert out.exit_code == 0 and "stopped" in out.output and "second answer" in out.output

    def late(text):
        time.sleep(0.2)
        return RUN.format("echo x")

    out = _chat(Model([late, "never"]), "--turn-timeout", "0.1", typed="one\n/quit\n")
    assert out.exit_code == 0 and "longer than 0.1 s" in out.output
    assert _chat(Model(), "--turn-timeout", "0").exit_code == 2
