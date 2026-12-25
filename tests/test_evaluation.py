"""``sallm eval``: scenario files, scoring, the runner and the report (scripted model)."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from sallm import Agent, llm
from sallm.cli.chat import app
from sallm.evaluation import (
    Expectation,
    ScenarioRun,
    TurnRecord,
    builtin_scenarios,
    compare,
    contains_needle,
    declines,
    load_scenarios,
    load_script,
    parse_scenario,
    run_scenario,
    run_suite,
    score_answer,
    summarize_runs,
)
from tests.fakes import Embedder, Model
from tests.test_memory_vector import InMemoryVectorStore


def fake_agent(**kwargs) -> Agent:
    return Agent(
        **{"model": "openai/fake", **kwargs},
        embedder=Embedder(),
        vector_store=InMemoryVectorStore(8),
    )


def run(data: dict, model: Model, **options) -> ScenarioRun:
    with model.installed():
        return run_scenario(parse_scenario({"id": "t", **data}), options, make_agent=fake_agent)


# --- scenario files --------------------------------------------------------------------


def test_builtin_scenarios_ask_for_things_that_were_told():
    scenarios = builtin_scenarios()
    assert len(scenarios) >= 14
    for scenario in scenarios:
        told = "\n".join(scenario.files.values())
        for turn in scenario.turns:
            expect = turn.expect
            if expect is not None:
                if expect.source and "tools" not in scenario.tags:
                    assert contains_needle(told, expect.source), (scenario.id, turn.text)
                if expect.contains and "skills" not in scenario.tags:
                    given = [o for options in expect.contains for o in options]
                    assert not any(contains_needle(turn.text, o) for o in given), turn.text
            told += "\n" + turn.text


def test_text_can_be_built_from_passages_and_repeats():
    scenario = parse_scenario(
        {
            "id": "x",
            "turns": [{"user": ["Read: ", {"passage": "p"}, {"repeat": " {i};", "times": 3}]}],
        },
        passages={"p": "a text"},
    )
    assert scenario.turns[0].text == "Read: a text 1; 2; 3;"


@pytest.mark.parametrize(
    "turn, message",
    [
        ({"user": "a?", "expect": {"contain": ["x"]}}, "unknown key"),
        ({"user": "a?", "expect": {}}, "nothing to check"),
        ({"user": "a?", "expect": {"source": "x"}}, "nothing to check"),
        ({"user": "a?", "expect": {"unknown": True, "contains": ["x"]}}, "exclude each other"),
        ({"user": {"passage": "nope"}}, "unknown passage"),
        ({"say": "a"}, "needs one of"),
    ],
)
def test_mistakes_in_a_scenario_are_errors(turn, message):
    with pytest.raises(ValueError, match=message):
        parse_scenario({"id": "x", "turns": [turn]})


def test_a_folder_error_names_the_file(tmp_path):
    (tmp_path / "bad.json").write_text('{"id": "x"}')
    with pytest.raises(ValueError, match="bad.json"):
        load_scenarios(tmp_path)


def test_a_chat_script_with_expected_answers(tmp_path):
    script, expect = tmp_path / "s.txt", tmp_path / "s.jsonl"
    script.write_text("# notes\nThe code is 42.\nWhat is the code?\nWho am I?\n/quit\n")
    expect.write_text('{"question": "what is the  code?", "contains": ["42"]}\n')
    turns = load_script(script, expect).turns
    assert [t.text for t in turns] == ["The code is 42.", "What is the code?", "Who am I?"]
    assert [t.expect is not None for t in turns] == [False, True, False]


# --- scoring ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, needle, found",
    [
        ("The port is **6010**.", "6010", True),
        ("Port 16010", "6010", False),
        ("It is 1,827,159.", "1827159", True),
        ("That makes 1106.50", "1106.5", False),
        ("It costs 34.75.", "34.75", True),
        ("CONNECTIONERROR is caught", "ConnectionError", True),
        ("`MAX_ATTEMPTS` is 7", "MAX_ATTEMPTS", True),
    ],
)
def test_needles(text, needle, found):
    assert contains_needle(text, needle) is found


@pytest.mark.parametrize(
    "answer",
    [
        "I do not have information regarding the project budget.",
        "I don't know Dario's extension.",
        "You haven't told me your sister's birthday.",
        "The licence plate is not mentioned in our conversation.",
        "Information about Dario's extension is not available.",
        "Non ho informazioni sul costo dell'abbonamento.",
        "Non lo so.",
        "There's no budget figure in the briefing. Nothing in either memory entry mentions money.",
        "Negli appunti che ho non c'è nulla sul costo dell'abbonamento in palestra.",
        "Nothing in my notes says what it costs.",
    ],
)
def test_answers_that_decline(answer):
    assert declines(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Dario's extension is 219.",
        "The licence plate of your van is GR-771.",
        "L'abbonamento costa 40 euro al mese.",
        "Chiara works on the mobile app.",
        "The budget is 40,000 euros, and nothing else is planned.",
        "Il budget è di 40 euro, non è molto.",
        "",
    ],
)
def test_answers_that_do_not_decline(answer):
    assert not declines(answer)


def test_score_of_an_answer():
    expect = Expectation(contains=(("6010",), ("Tobias", "Lang")), tool="calc")
    score = score_answer(expect, "Port 6010.", tools_ok={"calc"})
    assert score.quality == pytest.approx(2 / 3)
    assert score.failed == ("missing Tobias / Lang",)
    assert not score.false_denial
    assert score_answer(expect, "I don't know.").false_denial
    assert score_answer(Expectation(unknown=True), "It is GR-771.").invented


# --- running ---------------------------------------------------------------------------


def test_each_turn_is_recorded():
    model = Model(["Noted.", "It is 42.", "```run\ncalc -e '6*7'\n```", "42"])
    result = run(
        {
            "tools": ["calc"],
            "turns": [
                {"user": "The code is 42."},
                {"user": "What is the code?", "expect": {"contains": ["42"], "source": "42"}},
                {"reopen": True},
                {"user": "6 times 7?", "expect": {"contains": ["42"], "tool": "calc"}},
            ],
        },
        model,
    )
    told, asked, reopened, tool = result.turns
    assert told.quality is None and told.error is None
    assert asked.quality == 1.0 and asked.source == "history"
    assert reopened.kind == "reopen"
    assert tool.quality == 1.0 and tool.tools == ["calc"]


def test_a_turn_that_raises_fails_its_check_and_the_next_one_runs():
    model = Model([ValueError("boom"), "yes"])
    check = {"contains": ["yes"]}
    result = run(
        {"turns": [{"user": "a?", "expect": check}, {"user": "b?", "expect": check}]}, model
    )
    assert [t.quality for t in result.turns] == [0.0, 1.0]
    assert "boom" in result.turns[0].error


def test_files_are_read_with_show_file():
    model = Model(["```run\nshow_file --name notes.txt\n```", "marigold", "x"])
    result = run(
        {
            "tools": ["show_file"],
            "files": {"notes.txt": "word: marigold"},
            "turns": [{"user": "Read it.", "expect": {"tool": "show_file"}}],
        },
        model,
    )
    assert result.turns[0].quality == 1.0
    assert any("word: marigold" in str(m["content"]) for m in model.chat_prompts[-1])


def test_calls_are_counted_and_the_hook_of_the_host_keeps_working(monkeypatch):
    from tests.test_think import _fake_litellm_response

    monkeypatch.setattr("sallm.llm.completion", lambda **kw: _fake_litellm_response("ok"))
    seen = []
    llm.set_usage_hook(seen.append)
    try:
        scenario = parse_scenario({"id": "t", "turns": [{"user": "hi"}]})
        result = run_scenario(scenario, make_agent=fake_agent)
        assert llm._usage_hook == seen.append
    finally:
        llm.set_usage_hook(None)
    assert result.turns[0].calls == len(seen) == 2  # answer and fact extraction
    assert result.turns[0].prompt_tokens == 2


def test_an_unknown_tool_stops_the_suite():
    scenario = parse_scenario({"id": "t", "tools": ["rm"], "turns": [{"user": "a"}]})
    with pytest.raises(ValueError, match="unknown tool"):
        run_suite([scenario], make_agent=fake_agent)


# --- report ----------------------------------------------------------------------------


def _run(qualities, tags=("recall",), **fields) -> ScenarioRun:
    turns = [
        TurnRecord(number=n, kind="ask", text="q", quality=q, calls=2, **fields)
        for n, q in enumerate(qualities, 1)
    ]
    return ScenarioRun(scenario="s", tags=list(tags), repeat=1, turns=turns)


def test_totals_and_comparison():
    before = summarize_runs([_run([1.0, 0.0]), _run([1.0, 0.5])])
    assert before["score"] == 0.625 and before["right"] == 0.5
    assert before["by_question"] == {"s#1": 1.0, "s#2": 0.25}
    assert before["invented"] is None  # no unanswerable question was asked
    now = summarize_runs([_run([0.5, 1.0, 1.0])])
    diff = compare(now, before)
    assert diff["better"] == {"s#2": (0.25, 1.0)}
    assert diff["worse"] == {"s#1": (1.0, 0.5)}
    assert diff["not_compared"] == ["s#3"]


def test_command_writes_a_report_and_can_fail(tmp_path, monkeypatch):
    monkeypatch.setattr("sallm.evaluation.run_suite", lambda *a, **k: [_run([1.0, 0.0])])
    out = tmp_path / "now.json"
    args = ["eval", "--only", "recall-after-filler", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    data = json.loads(out.read_text())
    assert data["summary"]["score"] == 0.5 and data["runs"][0]["scenario"] == "s"
    again = CliRunner().invoke(app, [*args, "--compare", str(out), "--fail-under", "0.8"])
    assert again.exit_code == 1 and "2 questions in both runs" in again.output
    assert CliRunner().invoke(app, ["eval", "--only", "nope"]).exit_code == 2
