"""Tools run as well-behaved child processes whatever they print, read or start."""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

from sallm.tools import CliTool, builtin_tools, clip_middle, run_many, run_tool, split_run_line
from sallm.tools.runner import UNQUOTED_HINT
from tests.fakes import Model, durable_agent


def _py(code: str, **kwargs) -> CliTool:
    return CliTool(name="t", argv=[sys.executable, "-c", code], **kwargs)


def _running(pid: int) -> bool:
    """False once the process is gone, or dead and only not waited for (state Z)."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _gone(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while _running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def test_output_that_is_not_utf8_does_not_raise():
    result = run_tool(_py("import sys; sys.stdout.buffer.write(b'ok \\xff\\xfe')"))
    assert result.returncode == 0 and result.stdout.startswith("ok ")


def test_tool_cannot_read_the_hosts_input():
    read_end, write_end = os.pipe()
    os.write(write_end, b"next user prompt\n")
    os.close(write_end)
    saved = os.dup(0)
    os.dup2(read_end, 0)
    try:
        result = run_tool(_py("import sys; print(repr(sys.stdin.readline()))"))
        assert result.stdout.strip() == "''"
        assert os.read(0, 100) == b"next user prompt\n"
    finally:
        os.dup2(saved, 0)
        os.close(saved)
        os.close(read_end)


SPAWN = (
    "import subprocess, sys, time;"
    "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
    "open(sys.argv[1], 'w').write(str(p.pid));"
    "time.sleep(60)"
)


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_timeout_also_kills_what_the_tool_started(tmp_path):
    pid_file = tmp_path / "pid"
    started = time.monotonic()
    result = run_tool(_py(SPAWN), [str(pid_file)], timeout=1)
    assert "timed out after 1s" in result.error
    assert time.monotonic() - started < 10
    assert _gone(int(pid_file.read_text()))


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_interrupting_a_batch_stops_every_tool(tmp_path, monkeypatch):
    """Ctrl-C reaches only the host now that tools have their own process group."""
    import sallm.tools.runner as runner

    files = [tmp_path / "a", tmp_path / "b"]

    def interrupted(futures):
        while not all(f.exists() and f.read_text() for f in files):
            time.sleep(0.02)
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "as_completed", interrupted)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run_many({"t": _py(SPAWN)}, [["t", str(f)] for f in files])
    assert time.monotonic() - started < 20
    assert all(_gone(int(f.read_text())) for f in files)


def test_env_and_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("KEEP_ME", "1")
    monkeypatch.setenv("SECRET", "2")
    code = "import os; print(os.getcwd(), os.environ.get('KEEP_ME'), os.environ.get('SECRET'), os.environ.get('NEW'))"
    result = run_tool(_py(code, env={"SECRET": None, "NEW": "3"}, cwd=str(tmp_path)))
    assert result.stdout.split() == [str(tmp_path), "1", "None", "3"]


def test_bad_argument_is_an_error_result():
    assert run_tool(_py("pass"), ["a\0b"]).error.startswith("Error running tool")


@pytest.mark.parametrize("limit", [1, 10, 60, 200, 999])
def test_clip_middle_stays_within_the_limit(limit):
    text = "A" * 500 + "Z" * 500
    clipped, cut = clip_middle(text, limit)
    assert len(clipped) <= limit and cut > 0
    if limit >= 60:
        assert clipped.startswith("A") and clipped.endswith("Z")
        assert f"[{cut} characters cut]" in clipped
        assert clipped.count("A") + clipped.count("Z") + cut == len(text)


def test_clip_middle_leaves_short_text_and_no_limit_alone():
    assert clip_middle("short", 5) == ("short", 0)
    assert clip_middle("x" * 100, 0) == ("x" * 100, 0)


@pytest.mark.parametrize(
    ("tool_limit", "agent_limit", "longest"),
    [(None, None, 4096 * 4), (None, 500, 500), (300, 500, 300), (0, 500, 50_001)],
)
def test_stored_output_is_limited(tmp_path, tool_limit, agent_limit, longest):
    tool = _py("print('x' * 50000)", max_output_chars=tool_limit)
    with Model(["```run\nt\n```", "done"]).installed():
        agent = durable_agent(tmp_path, tools=[tool], tool_output_chars=agent_limit)
        result = agent.ask("go")
    call = result["steps"][0]["tool_calls"][0]
    assert len(call["observation"]) <= longest
    assert (call["cut_chars"] > 0) == (longest < 50_000)
    stored = max(len(m.content) for m in agent.repo.list_messages("s"))
    assert stored <= longest + 600  # prefix, command line and nudge


def test_many_commands_all_run_and_leave_no_threads():
    before = threading.active_count()
    results = run_many({"t": _py("print(1)")}, [["t"]] * 20)
    assert [r.stdout.strip() for r in results] == ["1"] * 20
    assert threading.active_count() <= before


# --- values the model did not quote ------------------------------------------------------


@pytest.mark.parametrize(
    "line, output",
    [
        ("calc --expression 4821 * 379", "1827159"),
        ("calc -e '2 + 2'", "4"),
        ("calc 2 - 3", "-1"),
        ("calc --expression -5 + 3", "-2"),
        ("echo --text GREEN APPLE PIE", "GREEN APPLE PIE"),
        ("echo one two", "one two"),
    ],
)
def test_shipped_tools_take_unquoted_values(line, output):
    [result] = run_many(builtin_tools(), [split_run_line(line)])
    assert (result.returncode, result.observation) == (0, output)


def test_a_failed_call_says_to_quote_only_when_that_is_the_problem():
    strict = _py(
        "import argparse; p = argparse.ArgumentParser(); "
        "p.add_argument('--n', type=int); p.parse_args()"
    )
    assert run_tool(strict, ["--n", "1", "+", "2"]).observation.endswith(UNQUOTED_HINT)
    assert UNQUOTED_HINT not in run_tool(strict, ["--n", "x"]).observation
    assert UNQUOTED_HINT not in run_tool(strict, ["--n", "1"]).observation
