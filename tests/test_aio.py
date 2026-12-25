"""The agent from asyncio."""

from __future__ import annotations

import asyncio
import sys
import threading
import time

import pytest

from sallm import AsyncAgent, CliTool, TurnCancelled
from tests.fakes import Model, durable_agent
from tests.test_streaming import Server, _agent, _use

RUN = "```run\n{}\n```"


def test_ask_remember_and_close(tmp_path):
    model = Model(["hello", "again"], facts='{"facts":[{"text":"A fact.","source_message_ids":[]}]}')

    async def main():
        async with AsyncAgent(durable_agent(tmp_path)) as agent:
            ticks = []

            async def tick():
                while True:
                    ticks.append(1)
                    await asyncio.sleep(0.001)

            ticker = asyncio.create_task(tick())
            first, second = await asyncio.gather(agent.ask("a"), agent.ask("b"))
            assert {first["answer"], second["answer"]} == {"hello", "again"} and len(ticks) > 3
            assert (await agent.remember("Some text."))["facts"] == 1
            assert any(m.text == "A fact." for m in await agent.run(lambda a: a.memories()))
            ticker.cancel()
        with pytest.raises(RuntimeError):
            agent.agent.ask("x")

    with model.installed():
        asyncio.run(main())


def test_stream_gives_events_then_the_result(monkeypatch):
    _use(monkeypatch, Server("Hello there."))

    async def main():
        return [event async for event in AsyncAgent(_agent()).stream("hi")]

    events = asyncio.run(main())
    assert "".join(e["text"] for e in events if e["type"] == "text") == "Hello there."
    assert [e["type"] for e in events][-2:] == ["answer", "result"]
    assert events[-1]["result"]["answer"] == "Hello there."


@pytest.mark.parametrize("how", ["task", "method", "leave"])
def test_cancelling_stops_the_turn(monkeypatch, how):
    server = _use(monkeypatch, Server("word " * 2000, delay=0.02))

    async def main():
        agent = AsyncAgent(_agent())
        if how == "leave":
            events = agent.stream("go")
            async for event in events:
                if event["type"] == "text":
                    break
            await events.aclose()
        else:
            task = asyncio.create_task(agent.ask("go"))
            await asyncio.sleep(0.3)
            assert task.cancel() if how == "task" else agent.cancel()
            with pytest.raises(asyncio.CancelledError if how == "task" else TurnCancelled):
                await task
        assert agent.agent._limit is None  # the thread is free again
        await agent.close()

    started = time.perf_counter()
    asyncio.run(main())
    assert time.perf_counter() - started < 3 and server.closed.wait(2)


def test_an_async_check(tmp_path):
    log = tmp_path / "log"
    tool = CliTool("touch", [sys.executable, "-c", f"open({str(log)!r}, 'a').write('x')"])
    model = Model([RUN.format("touch"), "done", RUN.format("touch"), "never"])
    main_thread = threading.get_ident()

    async def allow(call):
        assert threading.get_ident() == main_thread
        await asyncio.sleep(0.01)
        return True

    async def forever(call):
        await asyncio.sleep(60)

    async def main():
        inner = _agent()
        inner.tools = {"touch": tool}
        inner.before_tool = allow
        agent = AsyncAgent(inner)
        assert (await agent.ask("go"))["answer"] == "done" and log.read_text() == "x"
        assert inner.before_tool is allow
        inner.before_tool = forever
        task = asyncio.create_task(agent.ask("go"))
        await asyncio.sleep(0.3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert log.read_text() == "x"

    with model.installed():
        asyncio.run(main())
