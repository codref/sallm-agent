"""Token estimates follow the counts the server reports."""

from __future__ import annotations

from unittest.mock import patch

from sallm.context import TokenRatio, estimate_tokens
from sallm.messages import user
from sallm.models import ModelProfile
from sallm.prompt import Prompt
from sallm.receipt import compile_prompt_messages
from tests.fakes import Model, durable_agent, reply


def _observe(ratio: TokenRatio, chars_per_token: float, tokens: int = 2000):
    text = "x" * int(tokens * chars_per_token)
    ratio.observe([user(text)], tokens + TokenRatio.MESSAGE_TOKENS)


def test_denser_text_takes_effect_at_once_and_lighter_text_on_the_next_turn():
    ratio = TokenRatio()
    _observe(ratio, 2.5)
    assert ratio.value == 2.5
    _observe(ratio, 3.6)
    assert ratio.value == 2.5
    assert ratio.settle() == 3.6


def test_small_differences_and_cached_counts_change_nothing():
    ratio = TokenRatio()
    _observe(ratio, 3.8)
    assert ratio.settle() == 4.0
    # Only the tokens that were not cached: looks like very light text.
    ratio.observe([user("x" * 40_000)], 600)
    assert ratio.settle() == 4.0
    ratio.observe([user("x" * 100)], 300)
    ratio.observe([user([{"type": "text", "text": "x"}])], 3000)
    assert ratio.settle() == 4.0


def test_budgets_are_counted_with_the_ratio():
    profile = ModelProfile(recent_history_tokens=1000)
    history = [user(f"{n} " + "y" * 1000) for n in range(12)]

    def sent(ratio):
        view, receipt = compile_prompt_messages(
            profile=profile, prompt=Prompt(tools_text=""), recent_messages=history, hits=[],
            chars_per_token=ratio,
        )
        return sum(len(m["content"]) for m in view[1:]), receipt

    wide, _ = sent(4.0)
    narrow, receipt = sent(2.0)
    assert narrow < 0.7 * wide
    assert receipt.as_dict()["chars_per_token"] == 2.0
    assert estimate_tokens("y" * 100, 2.0) == 50


def test_receipt_has_both_counts_and_the_agent_learns(tmp_path):
    dense = "0123456789" * 400  # one token per character

    def counted(*, messages, **kwargs):
        out = reply("ok")
        out["usage"]["prompt_tokens"] = sum(len(m["content"]) for m in messages) // 2
        return out

    agent = durable_agent(tmp_path)
    with Model().installed(), patch("sallm.turn.complete", counted):
        first = agent.ask(dense)["receipt"]
        second = agent.ask("again")["receipt"]
    assert first["chars_per_token"] == 4.0
    assert first["prompt_tokens"] > 1.5 * first["total_tokens"]
    assert second["chars_per_token"] == 2.0
    assert abs(second["prompt_tokens"] - second["total_tokens"]) < 0.1 * second["prompt_tokens"]
