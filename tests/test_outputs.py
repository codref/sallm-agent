"""Long tool results can be looked up after they were cut."""

from __future__ import annotations

import sys

import pytest

from sallm import CliTool
from sallm.outputs import KEEP_RESULTS, ToolOutputs
from sallm.tools import ToolResult
from sallm.tools.read_output import find, read
from tests.fakes import Model, durable_agent

RUN = "```run\n{}\n```"
LONG = "print('\\n'.join(f'line {i} value {i*7}' for i in range(5000)))"


def _tool():
    return CliTool(name="dump", argv=[sys.executable, "-c", LONG], max_output_chars=600)


def _calls(result):
    return [c for s in result["steps"] for c in s.get("tool_calls") or []]


def test_the_model_can_look_up_what_was_cut(tmp_path):
    model = Model([
        RUN.format("dump"), RUN.format("read_output --id 1 --find line 2500"),
        RUN.format("read_output --id 1 --start 50000 --chars 100"), "17500",
    ])
    with model.installed():
        asked = []
        agent = durable_agent(tmp_path, tools=[_tool()], before_tool=lambda c: asked.append(c.name) or True)
        cut, found, part = _calls(agent.ask("go"))
        assert "to see them: read_output --id 1 --find TEXT" in cut["observation"]
        assert len(cut["observation"]) < 700 and "line 2500 value 17500" in found["observation"]
        assert part["observation"].startswith("[characters 50000 to 50100 of ")
        assert asked == ["dump"]  # reading its own results needs no approval
        # It is not in the system text, which has to stay the same, nor in the agent's tools.
        assert "read_output" not in model.chat_prompts[-1][0]["content"]
        assert list(agent.tools) == ["dump"]
        # Still there on a later turn, gone after clear().
        model.answers = [RUN.format("read_output --id 1 --find line 4999"), "ok"]
        assert "34993" in _calls(agent.ask("and the last?"))[0]["observation"]
        folder = tmp_path / "tool_output" / "s"
        assert folder.is_dir()
        agent.clear()
        assert not folder.exists()


def test_keeping_can_be_turned_off(tmp_path):
    model = Model([RUN.format("dump"), "ok"])
    with model.installed():
        agent = durable_agent(tmp_path, tools=[_tool()], keep_tool_output=False)
        [cut] = _calls(agent.ask("go"))
    assert "read_output" not in cut["observation"] and not (tmp_path / "tool_output").exists()


def test_only_the_newest_results_are_kept(tmp_path):
    outputs = ToolOutputs(tmp_path / "o")
    assert not outputs
    for i in range(KEEP_RESULTS + 5):
        assert outputs.save(ToolResult("t", stdout=f"out {i}", stderr="err")) == i + 1
    assert outputs._ids() == list(range(6, KEEP_RESULTS + 6))
    assert (tmp_path / "o" / "6.txt").read_text() == "out 5\n[stderr]\nerr"
    (tmp_path / "file").write_text("")
    assert ToolOutputs(tmp_path / "file" / "o").save(ToolResult("t", stdout="x")) is None


@pytest.mark.parametrize(
    "start, chars, expected",
    [(0, 4, "[characters 0 to 4 of 10]\n0123\n[next: --start 4]"),
     (8, 9, "[characters 8 to 10 of 10]\n89\n[end of the output]"),
     (10, 5, "There are only 10 characters."), (-5, 0, "[characters 0 to 1 of 10]\n0\n[next: --start 1]")],
)
def test_reading_a_part(start, chars, expected):
    assert read("0123456789", start, chars) == expected


def test_finding_text():
    text = "x" * 1000 + "Total: 42" + "y" * 1000
    assert "Total: 42" in find(text, "total") and find(text, "total").startswith("[at 1000]")
    assert "not in this output" in find(text, "nope")
    assert "matches in all" in find(("k" + "." * 500) * 20, "k")
