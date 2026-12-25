"""Progress of a turn, for ``Agent.ask(on_event=...)``.

The callback gets one dict per event, in the thread that called ``ask``. ``type`` is one of:

* ``status``: a stage begins. ``stage`` is ``control``, ``memory``, ``model`` (with ``step``) or
  ``facts`` (after the answer).
* ``thinking``: the model reasons before it replies. Once per model call.
* ``text``: the next piece of the reply, in ``text``. Tool calls are never part of it.
* ``discard``: drop the ``text`` of this step. It was not the answer: a tool call followed, or
  the reply broke off and is requested again.
* ``tool_start`` with ``name`` and ``command``, ``tool_end`` also with ``returncode``,
  ``observation`` and ``refused``.
* ``answer``: the final answer, in ``text``. It is stored, and can differ from the streamed text.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from .streaming import VisibleText

logger = logging.getLogger(__name__)

OnEvent = Callable[[dict[str, Any]], Any]


class Events:
    """Sends the events of one turn. An error in the callback is reported once and ends them."""

    def __init__(self, callback: OnEvent | None, warn: Callable[[str, BaseException], None]):
        self._callback = callback
        self._warn = warn
        self._step = 0
        self._text = VisibleText()
        self._thinking = False

    def __bool__(self) -> bool:
        return self._callback is not None

    def send(self, type_: str, **fields: Any) -> None:
        if self._callback is None:
            return
        try:
            self._callback({"type": type_, **fields})
        except Exception as exc:  # noqa: BLE001 - a display problem must not cost the answer
            self._callback = None
            self._warn("on_event", exc)

    def model_call(self) -> None:
        self._step += 1
        self._new_reply()
        self.send("status", stage="model", step=self._step)

    def _new_reply(self) -> None:
        self._text = VisibleText()
        self._thinking = False

    def on_delta(self, kind: str, piece: str) -> None:
        """For ``complete(on_delta=...)``."""
        if kind == "restart":
            self.discard()
        elif kind == "thinking":
            if not self._thinking:
                self._thinking = True
                self.send("thinking", step=self._step)
        elif kind == "text":
            new = self._text.add(piece)
            if new:
                self.send("text", text=new, step=self._step)

    def discard(self) -> None:
        if self._text.shown:
            self.send("discard", step=self._step)
        self._new_reply()
