"""Using an agent from asyncio."""

from __future__ import annotations

import asyncio
import inspect
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, AsyncIterator, Callable

from .agent import Agent
from .results import RememberResult, TurnResult


class AsyncAgent:
    """Runs an :class:`Agent` in a thread of its own, so the event loop is never blocked.

    ``before_tool`` may be an ``async def`` function. Calls on one agent run one after another.
    Everything else is the wrapped :attr:`agent`; use it directly only between calls.
    """

    def __init__(self, agent: Agent):
        self.agent = agent
        # One thread: turns must not overlap, and SQLite connections belong to a thread.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sallm-agent")
        self._asking: Future | None = None  # an async before_tool that has not answered yet

    async def _call(self, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` in the agent's thread. Cancelling the task stops the turn first."""
        loop = asyncio.get_running_loop()
        check = self.agent.before_tool
        started = False

        def work() -> Any:
            nonlocal started
            started = True
            if check is not None and inspect.iscoroutinefunction(check):

                def ask_in_loop(call):
                    self._asking = asyncio.run_coroutine_threadsafe(check(call), loop)
                    try:
                        return self._asking.result()
                    finally:
                        self._asking = None

                self.agent.before_tool = ask_in_loop
            try:
                return fn()
            finally:
                self.agent.before_tool = check

        future = loop.run_in_executor(self._pool, work)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            if not started:
                future.cancel()
            while not future.done():
                self.cancel()
                await asyncio.wait([future], timeout=0.05)
            if not future.cancelled():
                future.exception()  # seen: the cancellation is what the caller gets
            raise

    async def ask(self, user_text: str, **kwargs: Any) -> TurnResult:
        """:meth:`Agent.ask`. ``on_event`` is called in the event loop's thread."""
        on_event = kwargs.pop("on_event", None)
        if on_event is not None:
            loop = asyncio.get_running_loop()
            kwargs["on_event"] = lambda event: loop.call_soon_threadsafe(on_event, event)
        return await self._call(lambda: self.agent.ask(user_text, **kwargs))

    async def stream(self, user_text: str, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
        """The events of a turn (see :mod:`sallm.events`), then ``{"type": "result", ...}``.

        Leaving the loop early stops the turn, once the iterator is closed.
        """
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        turn = asyncio.ensure_future(self.ask(user_text, on_event=queue.put_nowait, **kwargs))
        turn.add_done_callback(lambda _: queue.put_nowait({"type": ""}))
        try:
            while True:
                event = await queue.get()
                if not event["type"]:
                    break
                yield event
            yield {"type": "result", "result": await turn}
        finally:
            if not turn.done():
                turn.cancel()
                await asyncio.wait([turn])

    async def remember(self, text: str, **kwargs: Any) -> RememberResult:
        """:meth:`Agent.remember`. It is not a turn: once begun it runs to its end."""
        return await self._call(lambda: self.agent.remember(text, **kwargs))

    async def drain_extracts(self) -> int:
        return await self._call(self.agent.drain_extracts)

    async def run(self, fn: Callable[[Agent], Any]) -> Any:
        """Call ``fn(agent)`` in the agent's thread, for the methods without a wrapper."""
        return await self._call(lambda: fn(self.agent))

    def cancel(self) -> bool:
        """:meth:`Agent.cancel`. Also ends the wait for an async ``before_tool``."""
        running = self.agent.cancel()
        asking = self._asking
        if running and asking is not None:
            asking.cancel()
        return running

    async def close(self) -> None:
        await self._call(self.agent.close)
        self._pool.shutdown(wait=False)

    async def __aenter__(self) -> "AsyncAgent":
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()
