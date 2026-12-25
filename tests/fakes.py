"""Shared fakes: a scripted model and an embedder that can be switched off."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from unittest.mock import patch

from sallm import Agent
from tests.test_memory_vector import InMemoryVectorStore

KEEP = '{"goal":"g","action":"keep","skill":"converse","retrieval_query":""}'


def reply(content: str) -> dict:
    return {
        "content": content,
        "reasoning": None,
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        "elapsed_ms": 1.0,
    }


class Embedder:
    """Distinct vectors per text; ``down = True`` makes every call fail."""

    dimensions = 8

    def __init__(self):
        self.down = False
        self.calls = 0

    def embed(self, text: str) -> list[float]:
        self.calls += 1
        if self.down:
            raise ConnectionError("embedder down")
        digest = hashlib.sha256(text.encode()).digest()
        return [byte / 255 for byte in digest[:8]]


class Model:
    """Answers by kind of call. ``answers`` are for the chat calls, ``facts`` for extraction.

    An item that is an exception is raised; ``facts``, ``control`` and ``outdated`` (the
    answer to "which stored fact is no longer true") may be callables that get the prompt text.
    """

    def __init__(self, answers=(), facts='{"facts":[]}', control=KEEP, outdated="0"):
        self.answers = list(answers)
        self.facts = facts
        self.control = control
        self.outdated = outdated
        self.check_prompts: list[str] = []
        self.chat_prompts: list[list[dict]] = []
        self.extract_prompts: list[str] = []

    def __call__(self, *, messages, **kwargs):
        text = str(messages[0]["content"]) if messages else ""
        if "You route a long-running" in text:
            return self._give(self.control, text)
        if "Transcript:" in text:
            self.extract_prompts.append(text)
            return self._give(self.facts, text)
        if text.startswith("Stored facts:"):
            self.check_prompts.append(text)
            return self._give(self.outdated, text)
        self.chat_prompts.append(messages)
        return self._give(self.answers.pop(0) if self.answers else "ok", text)

    @staticmethod
    def _give(item, text):
        if callable(item):
            item = item(text)
        if isinstance(item, BaseException):
            raise item
        return reply(item)

    @contextmanager
    def installed(self):
        with patch("sallm.turn.complete", self), patch("sallm.control.complete", self):
            yield self


def durable_agent(tmp_path, *, embedder=None, store=None, **kwargs) -> Agent:
    return Agent(
        model="openai/fake",
        state_path=tmp_path / "state.db",
        session_id="s",
        embedder=embedder or Embedder(),
        vector_store=store or InMemoryVectorStore(8),
        **kwargs,
    )
