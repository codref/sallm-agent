"""Reading a streamed model reply, and showing only the part of it that is meant for the user."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Callable

#: Every way a tool call or a file payload can begin (see :mod:`sallm.tools.calls`), and stray
#: closing tags. Text from there on is never shown.
_OPENERS = (
    "```run",
    "```file",
    "<tool_call",
    "<function=",
    "<|tool_call",
    "</tool_call",
    "</function",
    "</parameter",
    "</run",
)
_OPENER_RE = re.compile("|".join(re.escape(o) for o in _OPENERS), re.IGNORECASE)
_LONGEST = max(len(o) for o in _OPENERS)


def visible_length(text: str) -> int:
    """How much of an unfinished reply is certainly not part of a tool call."""
    found = _OPENER_RE.search(text)
    if found:
        return len(text[: found.start()].rstrip())
    tail = text[-_LONGEST:].lower()
    for start in range(len(tail)):
        if any(opener.startswith(tail[start:]) for opener in _OPENERS):
            return len(text[: len(text) - len(tail) + start].rstrip())
    # Blank space at the end may be the gap before a call.
    return len(text.rstrip())


class VisibleText:
    """Turns pieces of a reply into the pieces that can be shown."""

    def __init__(self) -> None:
        self.text = ""
        self.shown = 0

    def add(self, piece: str) -> str:
        self.text += piece
        end = visible_length(self.text)
        if end <= self.shown:
            return ""
        new = self.text[self.shown : end]
        if not self.shown:
            new = new.lstrip()
        self.shown = end
        return new


def _close(response) -> None:
    """End the request, so that the server stops writing a reply nobody waits for."""
    stream = getattr(response, "completion_stream", None)
    inner = (getattr(stream, name, None) for name in ("streaming_response", "response"))
    for part in (response, stream, *inner):
        close = getattr(part, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001 - it is being thrown away
                pass


def is_stream(response) -> bool:
    return hasattr(response, "__next__") or (
        hasattr(response, "__iter__") and not hasattr(response, "choices")
    )


def read_stream(response, emit: Callable[[tuple[str, str]], None]):
    """Read a LiteLLM stream to its end and return it in the shape of a complete response.

    ``emit`` gets ``("text", piece)`` and ``("thinking", piece)``; an exception it raises ends
    the request. Usage is only what the server reported, never an estimate.
    """
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, SimpleNamespace] = {}
    finish_reason = None
    usage = None
    try:
        for chunk in response:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            emit(("", ""))  # also a chunk without text shows whether anybody still waits
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            finish_reason = getattr(choices[0], "finish_reason", None) or finish_reason
            delta = getattr(choices[0], "delta", None)
            thought = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if isinstance(thought, str) and thought:
                reasoning.append(thought)
                emit(("thinking", thought))
            piece = getattr(delta, "content", None)
            if piece:
                content.append(piece)
                emit(("text", piece))
            for position, part in enumerate(getattr(delta, "tool_calls", None) or []):
                index = getattr(part, "index", None)
                call = calls.setdefault(
                    position if index is None else index, SimpleNamespace(name="", arguments="")
                )
                fn = getattr(part, "function", None)
                call.name += getattr(fn, "name", None) or ""
                call.arguments += getattr(fn, "arguments", None) or ""
    finally:
        _close(response)
    message = SimpleNamespace(
        content="".join(content),
        reasoning_content="".join(reasoning) or None,
        tool_calls=[SimpleNamespace(function=calls[i]) for i in sorted(calls)] or None,
    )
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)
