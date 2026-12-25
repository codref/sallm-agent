"""A turn keeps its question, its answer and its place in the session when things go wrong."""

from __future__ import annotations

import sys

import pytest

from sallm import Agent, CliTool, ModelProfile
from sallm.messages import assistant, user
from sallm.prompt import EMPTY_ANSWER_TEXT, FAILED_TURN_TEXT, RESULTS_PREFIX, Prompt
from sallm.receipt import TURN_QUESTION_KEY, compile_prompt_messages
from tests.fakes import Embedder, Model, durable_agent

QUESTION = "QUESTION-XYZ: read the file and summarise it"
BIG = CliTool(
    name="big",
    argv=[sys.executable, "-c", "print('first line'); print('x' * 200000); print('LAST LINE')"],
    summary="prints a lot",
)


def _text(messages) -> str:
    return "\n".join(str(m["content"]) for m in messages)


def _question(text: str) -> dict:
    return {**user(text), TURN_QUESTION_KEY: True}


# --- the question stays in the prompt -------------------------------------------------


def test_question_survives_a_huge_tool_result(tmp_path):
    model = Model(["```run\nbig\n```", "done"])
    with model.installed():
        agent = durable_agent(tmp_path, tools=[BIG])
        result = agent.ask(QUESTION)
    after_tool = _text(model.chat_prompts[1])
    assert QUESTION in after_tool
    assert "first line" in after_tool and "LAST LINE" in after_tool  # both ends are kept
    assert result["receipt"]["total_tokens"] <= agent.profile.prompt_budget
    history = next(s for s in result["receipt"]["sections"] if s["name"] == "history")
    assert "cut=1" in history["note"]


@pytest.mark.parametrize("steps", [1, 2, 5, 12])
@pytest.mark.parametrize("size", [40, 3_000, 50_000])
def test_question_and_newest_result_always_fit(steps, size):
    profile = ModelProfile(prompt_budget=2000, recent_history_tokens=900)
    history = [user("old question"), assistant("old answer " * 200), _question(QUESTION)]
    for i in range(steps):
        history.append(assistant(f"```run\nbig {i}\n```"))
        history.append(user(f"{RESULTS_PREFIX}$ big {i}\n" + "y" * size + f"\nEND-{i}"))
    messages, receipt = compile_prompt_messages(
        profile=profile, prompt=Prompt(), recent_messages=history, hits=[]
    )
    text = _text(messages)
    assert QUESTION in text
    assert f"$ big {steps - 1}" in text and f"END-{steps - 1}" in text
    assert receipt.total_tokens <= profile.prompt_budget
    kept_roles = [m["role"] for m in messages]
    assert kept_roles.index("user") < kept_roles.index("assistant")


def test_question_survives_a_system_text_that_fills_the_prompt():
    profile = ModelProfile(prompt_budget=400, recent_history_tokens=200)
    messages, receipt = compile_prompt_messages(
        profile=profile,
        prompt=Prompt(extra="rule " * 2000),
        recent_messages=[_question(QUESTION)],
        hits=[],
    )
    assert messages[-1]["content"] == QUESTION
    assert receipt.total_tokens <= profile.prompt_budget


def test_an_oversized_question_keeps_both_ends():
    profile = ModelProfile(prompt_budget=2000, recent_history_tokens=500)
    messages, _ = compile_prompt_messages(
        profile=profile,
        prompt=Prompt(),
        recent_messages=[_question("START " + "z" * 50_000 + " what is the code?")],
        hits=[],
    )
    assert messages[-1]["content"].startswith("START")
    assert messages[-1]["content"].endswith("what is the code?")


# --- the answer is kept ----------------------------------------------------------------


def test_answer_survives_an_embedder_outage_and_memory_catches_up(tmp_path):
    embedder = Embedder()
    model = Model(["THE ANSWER", "second"])
    with model.installed():
        agent = durable_agent(tmp_path, embedder=embedder)
        embedder.down = True
        result = agent.ask("Remember that the code is BLUE-1.")
        assert result["answer"] == "THE ANSWER"
        assert any(w.startswith("retrieval") for w in result["warnings"])
        assert "retrieval_failed" in result["receipt"]["fallbacks"]
        assert [m.role for m in agent.repo.list_messages("s")] == ["user", "assistant"]
        assert agent.repo.unindexed_chunks("s")
        # One failed request per outage turn, not one per use of the embedder.
        assert embedder.calls == 1

        embedder.down = False
        result = agent.ask("Thanks, noted.")
    assert result["warnings"] == []
    assert agent.repo.unindexed_chunks("s") == []


def test_answer_survives_a_failed_extraction_which_is_retried(tmp_path):
    model = Model(["first", "second"], facts=RuntimeError("model 500"))
    with model.installed():
        agent = durable_agent(tmp_path)
        result = agent.ask("The code is BLUE-1.")
        assert result["answer"] == "first"
        assert result["warnings"] == ["extraction: RuntimeError: model 500"]
        assert agent.repo.count_pending_extracts("s") == 1

        model.facts = '{"facts":[]}'
        assert agent.ask("Thanks.")["warnings"] == []
    # The next turn read both.
    assert "BLUE-1" in model.extract_prompts[-1] and "Thanks." in model.extract_prompts[-1]
    assert agent.repo.count_pending_extracts("s") == 0


def test_interrupting_the_extraction_keeps_the_answer_and_the_job(tmp_path):
    model = Model(["first", "second"], facts=KeyboardInterrupt())
    with model.installed():
        agent = durable_agent(tmp_path)
        with pytest.raises(KeyboardInterrupt):
            agent.ask("The code is BLUE-1.")
        stored = [(m.role, m.content) for m in agent.repo.list_messages("s")]
        assert stored == [("user", "The code is BLUE-1."), ("assistant", "first")]
        model.facts = '{"facts":[]}'
        agent.ask("Thanks.")
    assert "BLUE-1" in model.extract_prompts[-1].split("Transcript:")[1]
    assert agent.repo.count_pending_extracts("s") == 0


def test_session_opens_while_the_embedder_is_down(tmp_path):
    embedder = Embedder()
    with Model(["one"]).installed():
        agent = durable_agent(tmp_path, embedder=embedder)
        embedder.down = True
        agent.ask("The code is BLUE-1.")
        reopened = durable_agent(tmp_path, embedder=embedder)
    assert any("BLUE-1" in m["content"] for m in reopened.messages)


def test_extraction_reads_the_answer_of_its_own_turn(tmp_path):
    model = Model(["The deploy finished at noon."])
    with model.installed():
        durable_agent(tmp_path).ask("Is the deploy done?")
    assert "The deploy finished at noon." in model.extract_prompts[0]


def test_failed_controller_call_falls_back(tmp_path):
    model = Model(["fine"], control=RuntimeError("bad helper"))
    with model.installed():
        result = durable_agent(tmp_path, always_control=True).ask("hello")
    assert result["answer"] == "fine"
    assert "control_failed" in result["receipt"]["fallbacks"]


# --- a failed turn is closed -----------------------------------------------------------


@pytest.mark.parametrize("error", [RuntimeError("model 500"), KeyboardInterrupt()])
def test_failed_turn_gets_a_note_and_is_not_forgotten(tmp_path, error):
    model = Model([error, "second answer"])
    with model.installed():
        agent = durable_agent(tmp_path)
        with pytest.raises(type(error)):
            agent.ask("The code is BLUE-1.")
        stored = [(m.role, m.kind) for m in agent.repo.list_messages("s")]
        assert stored == [("user", "chat"), ("assistant", "failed")]
        agent.ask("second question")
    roles = [m["role"] for m in model.chat_prompts[-1] if "[Turn notes]" not in m["content"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert FAILED_TURN_TEXT in _text(model.chat_prompts[-1])
    # What the user said still reaches memory; the note does not.
    assert any("BLUE-1" in c.text and c.indexed for c in agent.repo.list_chunks("s"))
    assert "BLUE-1" in model.extract_prompts[-1]
    assert FAILED_TURN_TEXT not in model.extract_prompts[-1]


def test_failed_turn_in_memory_mode():
    model = Model([RuntimeError("model 500"), "ok"])
    with model.installed():
        agent = Agent(tools={}, model="openai/fake")
        with pytest.raises(RuntimeError):
            agent.ask("first")
        agent.ask("second")
    assert [m["role"] for m in model.chat_prompts[-1]] == ["system", "user", "assistant", "user"]


def test_an_empty_answer_is_a_warning_and_not_left_blank_in_the_history(tmp_path):
    model = Model(["", "Bruno has 219."])
    with model.installed():
        agent = durable_agent(tmp_path)
        first = agent.ask("Who has extension 204?")
        agent.ask("And 219?")
    assert first["answer"] == ""
    assert first["warnings"] == ["answer: the model returned an empty reply"]
    # A blank reply makes the model answer the earlier question in the next turn.
    replies = [m["content"] for m in model.chat_prompts[-1] if m["role"] == "assistant"]
    assert replies == [EMPTY_ANSWER_TEXT]
