"""Repeat-failure guard: an identical failing call is refused after N failures."""

from __future__ import annotations

import sys
from unittest.mock import patch

from sallm.tools import CliTool
from sallm.turn import TurnRunner, call_key, run_many

from tests.test_step_limits import _agent, _llm

# Fails with exit 1 unless an argument says "ok".
_FLAKY = CliTool(
    name="fetch",
    argv=[
        sys.executable,
        "-c",
        "import sys; ok='ok' in sys.argv[1:]; print('fetched' if ok else 'timed out'); "
        "sys.exit(0 if ok else 1)",
    ],
)


def _run(agent, replies):
    queue = list(replies)

    def take(**kwargs):
        return _llm(queue.pop(0)) if queue else _llm("Done.")

    with patch("sallm.turn.complete", side_effect=take):
        return TurnRunner(agent).run_react(None, {"fetch": _FLAKY}, {})


def _run_block(args):
    return f"```run\nfetch {args}\n```"


def _observations(steps):
    return [c["observation"] for s in steps if s["kind"] == "action" for c in s["tool_calls"]]


def test_third_identical_failure_is_refused_without_running():
    agent = _agent(max_steps=10)
    calls = [_run_block("--url https://x/lb")] * 3
    with patch("sallm.turn.run_many", wraps=run_many) as rm:
        answer, steps, _, _ = _run(agent, [*calls, "Could not reach it."])
    obs = _observations(steps)
    assert "timed out" in obs[0] and "timed out" in obs[1]
    assert obs[2].startswith("Error: not run")
    assert "failed 2 times" in obs[2] and "timed out" in obs[2]
    assert rm.call_count == 2  # the third call never reached the runner
    assert answer == "Could not reach it."


def test_numeric_flags_do_not_make_a_new_call():
    agent = _agent(max_steps=10)
    replies = [
        _run_block("--url https://x/lb"),
        _run_block("--url https://x/lb --max-chars 30000"),
        _run_block("--max-chars=500 --url https://x/lb"),
    ]
    _, steps, _, _ = _run(agent, replies)
    assert _observations(steps)[2].startswith("Error: not run")


def test_different_args_and_successes_still_run():
    agent = _agent(max_steps=10)
    replies = [
        _run_block("--url https://x/lb"),
        _run_block("--url https://x/lb"),
        _run_block("--url https://y/other"),  # different call: runs
        _run_block("--url https://x/lb ok"),  # different positional: runs
    ]
    _, steps, _, _ = _run(agent, replies)
    obs = _observations(steps)
    assert "timed out" in obs[2]
    assert obs[3] == "fetched"


def test_parallel_batch_keeps_order_and_runs_the_rest():
    agent = _agent(max_steps=10)
    bad = "fetch --url https://x/lb"
    replies = [_run_block("--url https://x/lb")] * 2 + [f"```run\n{bad}\nfetch ok\n```"]
    _, steps, _, _ = _run(agent, replies)
    last = [s for s in steps if s["kind"] == "action"][-1]
    obs = [c["observation"] for c in last["tool_calls"]]
    assert obs[0].startswith("Error: not run")
    assert obs[1] == "fetched"


def test_guard_resets_each_turn_and_can_be_disabled():
    agent = _agent(max_steps=10)
    _run(agent, [_run_block("--url https://x/lb")] * 2)
    _, steps, _, _ = _run(agent, [_run_block("--url https://x/lb")])
    assert "timed out" in _observations(steps)[0]

    agent = _agent(max_steps=10)
    agent.repeat_failure_limit = 0
    _, steps, _, _ = _run(agent, [_run_block("--url https://x/lb")] * 3)
    assert all("timed out" in o for o in _observations(steps))


def test_call_key():
    assert call_key(["t", "--a", "1", "--b", "x"]) == call_key(["t", "--b", "x"])
    assert call_key(["t", "--b", "x", "p"]) == call_key(["t", "p", "--b=x"])
    assert call_key(["t", "--b", "x"]) != call_key(["t", "--b", "y"])
    assert call_key(["t", "--flag"]) == call_key(["t", "--flag"])
    assert call_key([]) == ()
