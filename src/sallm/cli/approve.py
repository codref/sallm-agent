"""Ask in the terminal before a tool runs (``sallm chat --approve``)."""

from __future__ import annotations

import shlex
from pathlib import Path

from rich.console import Console
from rich.text import Text

from sallm.approval import ToolCall

_SHOW_CHARS = 2000


def visible(text: str, keep: str = "") -> str:
    """*text* with control characters spelled out, so a command cannot hide part of itself."""
    return "".join(
        ch if ch.isprintable() or ch in keep else ch.encode("unicode_escape").decode()
        for ch in text
    )


class TerminalApproval:
    """A ``before_tool`` callback: y = run, n = refuse, a = always run this tool.

    Any other text refuses the call and is given to the model as the reason. ``only`` limits
    the questions to some tools. ``status`` is a running spinner, paused while asking.
    """

    def __init__(self, console: Console, *, only: set[str] | None = None):
        self.console = console
        self.only = only
        self.always: set[str] = set()
        self.status = None

    def __call__(self, call: ToolCall) -> bool | str:
        if call.name in self.always or (self.only is not None and call.name not in self.only):
            return True
        if self.status is not None:
            self.status.stop()
        try:
            return self._ask(call)
        finally:
            if self.status is not None:
                self.status.start()

    def _ask(self, call: ToolCall) -> bool | str:
        self.console.print(Text("run? ", style="bold yellow") + Text(visible(shlex.join(call.command))))
        for arg in call.args:
            path = Path(arg)
            if path.name.startswith("sallm-file-") and path.is_file():
                body = path.read_text(encoding="utf-8", errors="replace")
                self.console.print(Text(f"{path.name}:", style="dim"))
                self.console.print(Text(visible(body[:_SHOW_CHARS], keep="\n\t")))
                if len(body) > _SHOW_CHARS:
                    rest = len(body) - _SHOW_CHARS
                    self.console.print(Text(f"({rest} more characters, see {path})", style="yellow"))
        try:
            reply = self.console.input(
                "[dim]y = yes, n = no, a = always for this tool, or say why not:[/] "
            ).strip()
        except EOFError:
            return "nobody was there to allow it"
        answer = reply.lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("a", "always"):
            self.always.add(call.name)
            return True
        return False if answer in ("", "n", "no") else reply
