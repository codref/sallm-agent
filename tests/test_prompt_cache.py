"""Prompt layout keeps its start stable across turns (server KV cache reuse)."""

from __future__ import annotations

from sallm.memory.types import VectorHit
from sallm.messages import assistant, user
from sallm.models import ModelProfile
from sallm.prompt import Prompt
from sallm.receipt import (
    TURN_QUESTION_KEY,
    _stable_start,
    compile_prompt_messages,
)


def _question(text: str) -> dict:
    msg = user(text)
    msg[TURN_QUESTION_KEY] = True
    return msg


def _hit(text: str) -> VectorHit:
    return VectorHit(id=text, text=text, score=0.9)


def _compile(history, *, goal="", hits=(), profile=None):
    profile = profile or ModelProfile(prompt_budget=8000, recent_history_tokens=4000)
    return compile_prompt_messages(
        profile=profile,
        prompt=Prompt(goal=goal),
        recent_messages=list(history),
        hits=list(hits),
    )


def _common_prefix(a: list[dict], b: list[dict]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def test_system_message_ignores_goal_changes():
    first, _ = _compile([_question("hi")], goal="greet the user")
    second, _ = _compile([_question("hi")], goal="something else entirely")
    assert first[0] == second[0]
    assert "Current goal" not in first[0]["content"]


def test_goal_and_memory_sit_right_before_the_question():
    history = [user("old q"), assistant("old a"), _question("new q")]
    messages, receipt = _compile(history, goal="find the code", hits=[_hit("code=42")])
    context = messages[-2]
    assert context["role"] == "user"
    assert context["content"].startswith("[Retrieved memory]")
    assert "code=42" in context["content"]
    assert "Current goal: find the code" in context["content"]
    assert messages[-1] == {"role": "user", "content": "new q"}
    assert any(s.name == "turn_notes" for s in receipt.sections)


def test_next_turn_reuses_everything_before_the_old_turn_context():
    turn1 = [user("q0"), assistant("a0"), _question("q1")]
    msgs1, _ = _compile(turn1, goal="goal one", hits=[_hit("memory one")])
    turn2 = [*turn1, assistant("a1"), _question("q2")]
    msgs2, _ = _compile(turn2, goal="goal two", hits=[_hit("memory two")])
    # Turn 1 = system, q0, a0, context, q1. Only context onward may change.
    assert _common_prefix(msgs1, msgs2) == 3
    assert msgs2[3] == {"role": "user", "content": "q1"}


def test_turn_context_stays_put_during_tool_steps():
    base = [user("q0"), assistant("a0"), _question("q1")]
    msgs_a, _ = _compile(base, hits=[_hit("m")])
    steps = [*base, assistant("```run\ncalc 1+1\n```"), user("Tool results:\n2")]
    msgs_b, _ = _compile(steps, hits=[_hit("m")])
    assert msgs_b[: len(msgs_a)] == msgs_a


def test_no_context_message_without_memory_or_goal():
    messages, _ = _compile([user("q0"), assistant("a0"), _question("q1")])
    assert [m["content"] for m in messages[1:]] == ["q0", "a0", "q1"]


def test_stable_start_moves_in_steps():
    costs = [10] * 50
    starts = [_stable_start(costs[:n], budget=100, step=25) for n in range(1, 51)]
    assert starts[:10] == [0] * 10
    changes = sum(1 for a, b in zip(starts, starts[1:]) if a != b)
    # 400 tokens dropped over 40 turns in jumps of ~25 tokens, not 1 per turn.
    assert changes <= 17
    for a, b in zip(starts, starts[1:]):
        assert b >= a
        assert b - a <= 3  # one step (25 tokens) is 2-3 messages of 10


def test_history_start_is_stable_across_turns():
    # Each turn adds ~34 tokens; the step is 100, so the start should move about
    # every third turn once the window is full, not on every turn.
    profile = ModelProfile(prompt_budget=8000, recent_history_tokens=400)
    history: list[dict] = []
    firsts = []
    for i in range(40):
        history.append(_question(f"question number {i} " + "x" * 40))
        messages, _ = _compile(history, profile=profile)
        firsts.append(messages[1]["content"])
        history[-1] = user(history[-1]["content"])
        history.append(assistant(f"answer number {i} " + "y" * 40))
    changes = sum(1 for a, b in zip(firsts, firsts[1:]) if a != b)
    overflow_turns = sum(1 for f in firsts if not f.startswith("question number 0 "))
    assert overflow_turns > 20
    assert changes <= overflow_turns // 2


def test_helper_profile_uses_helper_model():
    profile = ModelProfile(model="big", helper_model="small")
    assert profile.helper().model == "small"
    assert ModelProfile(model="big").helper().model == "big"
