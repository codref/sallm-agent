"""Pluggable context optimizers — economy only (trim / summarize).

Owns: MaxMessages, SummarizeOverflow, estimate_tokens.
Does not own: vector stores, chunking, retrieval, embeddings, Agent loop.

Optimizers implement prepare(messages) -> view and optionally
compact(messages) -> (view, overflow). They must not mutate the input list.

Invariants:
- Preserve the system message at index 0 when present.
- Prefer keeping the tail intact (tool results / continue nudges).
- Return a new list (or a shallow copy); never mutate Agent.messages.
"""

from __future__ import annotations

import hashlib

from .messages import user

SUMMARY_PREFIX = "[Context summary of earlier conversation]\n"


#: Characters per token assumed until the server has reported real counts.
CHARS_PER_TOKEN = 4.0


def estimate_tokens(text: str, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    """Rough token estimate from the length of ``text``."""
    if not text:
        return 0
    return max(1, int(len(text) / chars_per_token))


class TokenRatio:
    """Characters per token of one conversation, learned from the counts a server reports.

    English prose has about four characters per token; code, logs and numbers have two or
    three, so a budget counted with four overflows the model's window. The value only moves
    on a clear difference, because every move shifts where the history starts and costs the
    server its prompt cache. It never exceeds the starting value: counting too many tokens is
    safe, and some servers report only the tokens they had not cached.
    """

    #: Tokens a chat template adds around each message.
    MESSAGE_TOKENS = 4
    #: Smaller prompts say little about the ratio.
    MIN_TOKENS = 300
    LOWEST = 1.5
    TOLERANCE = 0.08

    def __init__(self, start: float = CHARS_PER_TOKEN):
        self.start = float(start)
        self.value = self.start
        self._measured: float | None = None

    def observe(self, messages: list[dict], prompt_tokens: int) -> None:
        """Compare a sent prompt with its reported size. Takes effect at once if the text was
        denser than assumed, otherwise at the next :meth:`settle`."""
        contents = [m.get("content") or "" for m in messages]
        if not all(isinstance(c, str) for c in contents):
            return  # images
        tokens = int(prompt_tokens or 0) - self.MESSAGE_TOKENS * len(contents)
        if tokens < self.MIN_TOKENS:
            return
        measured = sum(len(c) for c in contents) / tokens
        self._measured = min(self.start, max(self.LOWEST, round(measured, 1)))
        if self._measured < self.value * (1 - self.TOLERANCE):
            self.value = self._measured

    def settle(self) -> float:
        """The value for a new turn: goes back up when the text got lighter again."""
        if self._measured is not None and self._measured > self.value * (1 + self.TOLERANCE):
            self.value = self._measured
        return self.value


def _split_system(messages: list[dict]):
    if messages and messages[0].get("role") == "system":
        return messages[0], messages[1:]
    return None, messages


def _join_messages(msgs: list[dict]) -> str:
    parts = []
    for m in msgs:
        role = m.get("role") or "?"
        content = m.get("content") or ""
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


class MaxMessages:
    """Keep system message + last `max_messages` non-system messages."""

    def __init__(self, max_messages: int = 40):
        if max_messages < 1:
            raise ValueError("max_messages must be >= 1")
        self.max_messages = max_messages

    def compact(self, messages: list[dict]) -> tuple[list[dict], list[dict]]:
        """Return (view, overflow). overflow = messages dropped from the view."""
        if not messages:
            return [], []
        system, rest = _split_system(messages)
        if len(rest) <= self.max_messages:
            view = [system, *rest] if system is not None else list(rest)
            return view, []
        overflow = list(rest[: -self.max_messages])
        trimmed = rest[-self.max_messages :]
        view = [system, *trimmed] if system is not None else list(trimmed)
        return view, overflow

    def prepare(self, messages: list[dict]) -> list[dict]:
        return self.compact(messages)[0]


class SummarizeOverflow:
    """When older turns exceed a token budget, inject one summary + keep the tail.

    Full transcript stays on Agent.messages. `summarize_fn(text) -> str` is
    caller-owned (LLM call, smaller model, or heuristic).
    """

    def __init__(
        self,
        threshold: int = 2000,
        keep_last: int = 10,
        summarize_fn=None,
    ):
        if threshold < 1:
            raise ValueError("threshold must be >= 1")
        if keep_last < 1:
            raise ValueError("keep_last must be >= 1")
        if summarize_fn is None:
            raise ValueError("summarize_fn is required")
        self.threshold = threshold
        self.keep_last = keep_last
        self.summarize_fn = summarize_fn
        self._cache_key: str | None = None
        self._cache_summary: str | None = None

    def on_clear(self):
        self._cache_key = None
        self._cache_summary = None

    def compact(self, messages: list[dict]) -> tuple[list[dict], list[dict]]:
        """Return (view, overflow). overflow = aged messages replaced by summary."""
        if not messages:
            return [], []
        system, rest = _split_system(messages)
        if len(rest) <= self.keep_last:
            return list(messages), []

        overflow = list(rest[: -self.keep_last])
        recent = rest[-self.keep_last :]
        overflow_text = _join_messages(overflow)
        if estimate_tokens(overflow_text) <= self.threshold:
            return list(messages), []

        key = hashlib.sha256(overflow_text.encode("utf-8")).hexdigest()
        if key != self._cache_key:
            summary = self.summarize_fn(overflow_text)
            self._cache_key = key
            self._cache_summary = summary if summary is not None else ""

        summary_msg = user(SUMMARY_PREFIX + (self._cache_summary or ""))
        if system is not None:
            view = [system, summary_msg, *recent]
        else:
            view = [summary_msg, *recent]
        return view, overflow

    def prepare(self, messages: list[dict]) -> list[dict]:
        return self.compact(messages)[0]
