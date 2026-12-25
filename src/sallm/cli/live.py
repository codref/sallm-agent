"""What a running turn is doing, shown under the prompt of ``sallm chat``."""

from __future__ import annotations

import shlex
from typing import Any

from rich.console import Console
from rich.text import Text

from .approve import visible

_STAGES = {
    "control": "looking at the question",
    "memory": "searching memory",
    "model": "waiting for the model",
    "facts": "noting facts",
}
_LINES = 12
_CHARS = 2000


class LiveTurn:
    """An ``on_event`` callback that keeps the spinner's text up to date.

    The unfinished answer is shown as plain text and disappears with the spinner; the caller
    then prints the final one.
    """

    def __init__(self, console: Console, status: Any):
        self.console = console
        self.status = status
        self.text = ""

    def _show(self, line: str) -> None:
        out = Text(f"{line} (Ctrl-C stops)", style="dim")
        if self.text:
            tail = "\n".join(self.text[-_CHARS:].splitlines()[-_LINES:])
            out.append("\n" + visible(tail, keep="\n\t"), style="not dim")
        self.status.update(out)

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "status":
            self.text = "" if event["stage"] == "model" else self.text
            self._show(_STAGES.get(event["stage"], event["stage"]))
        elif kind == "thinking":
            self._show("thinking")
        elif kind == "text":
            self.text += event["text"]
            self._show("writing")
        elif kind == "discard":
            self.text = ""
            self._show("working")
        elif kind == "tool_start":
            self._show("running " + visible(shlex.join(event["command"]))[:200])
        elif kind == "answer":
            self.text = event["text"]
            self._show("finishing")
