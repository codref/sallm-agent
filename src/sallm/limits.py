"""Ending a turn early: ``Agent.cancel()`` and the time limit of a turn.

One :class:`TurnLimit` is active while a turn runs. Model and embedding requests get no more
time than the turn has left, running tools are stopped, and the turn ends at its next step.
"""

from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from typing import Any, Callable, Iterator

# Requests may run this much past the limit, so that a request ended by it is always seen as such.
_MARGIN = 0.05
# A request that does not end by itself then is left behind.
_GRACE = 0.5


class TurnStopped(Exception):
    """The turn was ended before it had an answer."""


class TurnCancelled(TurnStopped):
    """``Agent.cancel()`` was called."""


class TurnTimeout(TurnStopped, TimeoutError):
    """The turn used up its time limit."""


class StopTurn(BaseException):
    """Carries a :class:`TurnStopped` out of the turn.

    A BaseException, because every stage of a turn turns an ``Exception`` into a warning and
    goes on. ``Agent.ask`` raises the :class:`TurnStopped` inside.
    """

    def __init__(self, error: TurnStopped):
        super().__init__(str(error))
        self.error = error


class _Abandoned(Exception):
    """Raised inside a request whose turn is over."""


class TurnLimit:
    """Time limit and cancel switch of one turn. ``cancel`` may be called from any thread."""

    def __init__(self, seconds: float | None = None):
        if seconds is not None and seconds <= 0:
            raise ValueError("the time limit of a turn must be above 0")
        self.seconds = seconds
        self._deadline = None if seconds is None else time.monotonic() + seconds
        self._cancelled = threading.Event()
        self._lock = threading.Lock()
        self._stoppers: list[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled.set()
            stoppers = list(self._stoppers)
        for stop in stoppers:
            stop()

    def remaining(self) -> float | None:
        """Seconds left, never below 0; None without a time limit."""
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())

    def check(self) -> None:
        """Raise :class:`StopTurn` when the turn has to end."""
        self.check_cancelled()
        if self.remaining() == 0.0:
            raise StopTurn(TurnTimeout(f"the turn took longer than {self.seconds:g} s"))

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise StopTurn(TurnCancelled("the turn was cancelled"))

    def cap(self, timeout):
        """*timeout* in seconds, or the time left when that is less."""
        left = self.remaining()
        if left is None:
            return timeout
        left += _MARGIN
        return min(timeout, left) if isinstance(timeout, (int, float)) else left

    def sleep(self, seconds: float) -> None:
        """Wait, but not past the end of the turn."""
        self._cancelled.wait(self.cap(seconds))

    def request(self, work: Callable[[Callable], Any], on_item: Callable | None = None):
        """Return ``work(emit)``, or end the turn as soon as it is cancelled or out of time.

        The work runs in a helper thread, because a thread that waits for a server cannot be
        interrupted. What it passes to ``emit`` reaches ``on_item`` in this thread. After the
        turn has ended ``emit`` raises, which lets the work close its connection.
        """
        inbox: queue.SimpleQueue = queue.SimpleQueue()
        over = threading.Event()

        def emit(item) -> None:
            if over.is_set():
                raise _Abandoned
            inbox.put(("item", item))

        def run() -> None:
            try:
                inbox.put(("done", work(emit)))
            except BaseException as exc:  # noqa: BLE001 - raised again in the turn's thread
                inbox.put(("failed", exc))

        context = copy_context()
        threading.Thread(target=context.run, args=(run,), name="sallm-request", daemon=True).start()
        with self.stopping(lambda: inbox.put(("stop", None))):
            try:
                while True:
                    left = self.remaining()
                    try:
                        kind, value = inbox.get(timeout=None if left is None else left + _GRACE)
                    except queue.Empty:
                        self.check()
                        continue
                    if kind == "done":
                        return value
                    if kind == "failed":
                        raise value
                    self.check()
                    if kind == "item" and on_item is not None:
                        on_item(value)
            finally:
                over.set()

    @contextmanager
    def stopping(self, stop: Callable[[], None]) -> Iterator[None]:
        """Call *stop* if the turn is cancelled inside the block."""
        with self._lock:
            self._stoppers.append(stop)
            cancelled = self.cancelled
        try:
            if cancelled:
                stop()
            yield
        finally:
            with self._lock:
                self._stoppers.remove(stop)

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Time spent in the block, such as waiting for the user, does not count."""
        started = time.monotonic()
        try:
            yield
        finally:
            if self._deadline is not None:
                self._deadline += time.monotonic() - started


class _NoLimit(TurnLimit):
    """Outside of a turn nothing can cancel a request, so it needs no thread."""

    def request(self, work, on_item=None):
        return work(on_item or (lambda item: None))


_active: ContextVar[TurnLimit | None] = ContextVar("sallm_turn_limit", default=None)
_NO_LIMIT = _NoLimit()


def current() -> TurnLimit:
    """The limit of the turn running in this thread, or one that never ends."""
    return _active.get() or _NO_LIMIT


def in_turn() -> bool:
    return _active.get() is not None


@contextmanager
def active(limit: TurnLimit) -> Iterator[TurnLimit]:
    token = _active.set(limit)
    try:
        yield limit
    finally:
        _active.reset(token)
