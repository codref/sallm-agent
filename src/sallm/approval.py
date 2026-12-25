"""Host control over tool calls: the ``before_tool`` callback of an Agent.

The callback gets a :class:`ToolCall` before anything runs and returns

* ``True`` to run it,
* ``False``, or the reason as text, to refuse it,
* a list such as ``["bash_run", "--command", "ls"]`` to run that instead.

Anything else, an error in the callback included, refuses the call: a mistake in the check must
not run a command.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Union

from .tools import CliTool


@dataclass(frozen=True)
class ToolCall:
    """One command the model wants to run."""

    name: str
    #: Arguments after the name. A payload written as a ```file block is a path here, and the
    #: file can be read while the callback runs.
    args: list[str] = field(default_factory=list)
    tool: CliTool | None = None
    session_id: str = ""

    @property
    def command(self) -> list[str]:
        return [self.name, *self.args]


BeforeTool = Callable[[ToolCall], Union[bool, str, list]]


@dataclass(frozen=True)
class Decision:
    """What to do with a call: run ``command``, or refuse it when that is None."""

    command: list[str] | None = None
    reason: str = ""
    problem: str = ""  # the callback itself went wrong


def decide(callback: BeforeTool, call: ToolCall) -> Decision:
    try:
        verdict = callback(call)
    except Exception as exc:  # noqa: BLE001 - a broken check refuses the call
        text = " ".join(str(exc).split())[:200]
        return Decision(problem=f"{call.name} not run, the check failed: {type(exc).__name__}: {text}")
    if verdict is True:
        return Decision(command=call.command)
    if verdict is False:
        return Decision()
    if isinstance(verdict, str):
        return Decision(reason=" ".join(verdict.split()))
    if (
        isinstance(verdict, (list, tuple))
        and verdict
        and all(isinstance(part, str) for part in verdict)
    ):
        return Decision(command=list(verdict))
    return Decision(
        problem=f"{call.name} not run, the check returned {verdict!r:.80} "
        "instead of True, False, a reason or a command"
    )
