"""Run scenarios through a real Agent and record each turn."""

from __future__ import annotations

import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from sallm import llm as llm_mod
from sallm.agent import Agent
from sallm.skills import Skill, SkillRegistry
from sallm.tools import BUILTIN_TOOL_NAMES, CliTool, builtin_tools

from .scenarios import Scenario, Turn
from .scoring import contains_needle, score_answer

SHOW_FILE = "show_file"


@dataclass
class TurnRecord:
    number: int
    kind: str
    text: str
    answer: str = ""
    seconds: float = 0.0
    calls: int = 0  # model calls, embeddings not counted
    prompt_tokens: int = 0
    completion_tokens: int = 0
    largest_prompt: int = 0  # of one model call, as counted by the server
    tools: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    # Only for turns with an expectation:
    quality: float | None = None
    failed: list[str] = field(default_factory=list)
    unknown: bool = False
    invented: bool = False
    false_denial: bool = False
    # Where the last prompt held the source text: memory | history | missing.
    source: str | None = None


@dataclass
class ScenarioRun:
    scenario: str
    tags: list[str]
    repeat: int
    turns: list[TurnRecord] = field(default_factory=list)


class _CallCounter:
    def __init__(self):
        self.calls = self.prompt_tokens = self.completion_tokens = self.largest = 0

    def __call__(self, event: dict) -> None:
        usage = event.get("usage") or {}
        self.calls += 1
        self.prompt_tokens += usage.get("prompt_tokens") or 0
        self.largest = max(self.largest, usage.get("prompt_tokens") or 0)
        self.completion_tokens += usage.get("completion_tokens") or 0


@contextmanager
def _counted_calls():
    """Count the model calls of this process; a hook the host installed keeps working."""
    counter = _CallCounter()
    before = llm_mod._usage_hook

    def hook(event):
        counter(event)
        if before is not None:
            before(event)

    llm_mod.set_usage_hook(hook)
    try:
        yield counter
    finally:
        llm_mod.set_usage_hook(before)


def _tools(scenario: Scenario, folder: Path) -> dict[str, CliTool]:
    tools = builtin_tools([name for name in scenario.tools if name != SHOW_FILE])
    if SHOW_FILE in scenario.tools:
        tools[SHOW_FILE] = CliTool(
            name=SHOW_FILE,
            argv=[sys.executable, "-P", "-m", "sallm.evaluation.show_file"],
            summary="Print a text file. Flags: --name FILE.",
            cwd=str(folder),
        )
    return tools


def _source_place(agent: Agent, question: str, source: str) -> str:
    """Where the last prompt held ``source``."""
    receipt = agent.last_receipt
    sent = {item["id"] for item in receipt.retrieved} if receipt is not None else set()
    hits = [h for h in [*agent._last_hits, *agent._last_spares] if h.id in sent]
    if any(
        contains_needle("\n".join([h.text, *((h.metadata or {}).get("corrected_by") or [])]), source)
        for h in hits
    ):
        return "memory"
    prompt: list[dict] = agent.last_prompt or []
    for message in prompt:
        content = message.get("content")
        if message.get("role") == "system" or not isinstance(content, str):
            continue
        if content == question or content.startswith("[Retrieved memory]"):
            continue
        if contains_needle(content, source):
            return "history"
    return "missing"


def _ask(agent: Agent, turn: Turn, record: TurnRecord) -> None:
    result = agent.ask(turn.text)
    record.answer = result["answer"]
    record.warnings = list(result.get("warnings") or [])
    calls = [call for step in result["steps"] for call in step.get("tool_calls") or []]
    record.tools = [call["action"] for call in calls]
    if turn.expect is None:
        return
    stack = result.get("stack") or []
    score = score_answer(
        turn.expect,
        record.answer,
        tools_ok={call["action"] for call in calls if call["returncode"] == 0},
        tools_run=set(record.tools),
        skill=stack[-1]["skill"] if stack else None,
    )
    record.quality = score.quality
    record.failed = list(score.failed)
    record.invented = score.invented
    record.false_denial = score.false_denial
    if turn.expect.source:
        record.source = _source_place(agent, turn.text, turn.expect.source)


def run_scenario(
    scenario: Scenario,
    agent_options: dict[str, Any] | None = None,
    *,
    repeat: int = 1,
    make_agent: Callable[..., Agent] = Agent,
) -> ScenarioRun:
    """One run in a fresh session. A turn that raises counts as failed, the next ones still run."""
    run = ScenarioRun(scenario=scenario.id, tags=list(scenario.tags), repeat=repeat)
    with tempfile.TemporaryDirectory(prefix="sallm-eval-") as tmp, _counted_calls() as counter:
        folder = Path(tmp) / "files"
        folder.mkdir()
        for name, text in scenario.files.items():
            (folder / name).write_text(text, encoding="utf-8")
        options = {
            **(agent_options or {}),
            **scenario.agent,
            "tools": _tools(scenario, folder),
            "session_id": f"eval-{scenario.id}",
            "state_path": Path(tmp) / "state.db",
        }

        def open_agent() -> Agent:
            skills = [
                Skill(**{**s, "tools": tuple(s["tools"]) if s.get("tools") is not None else None})
                for s in scenario.skills
            ]
            return make_agent(**options, skills=SkillRegistry(skills) if skills else None)

        agent = open_agent()
        for number, turn in enumerate(scenario.turns, 1):
            record = TurnRecord(number=number, kind=turn.kind, text=turn.text[:300])
            before = (counter.calls, counter.prompt_tokens, counter.completion_tokens)
            counter.largest = 0
            started = time.perf_counter()
            try:
                if turn.kind == "reopen":
                    agent.close()
                    agent = open_agent()
                elif turn.kind == "remember":
                    record.warnings = agent.remember(turn.text, source=turn.label)["warnings"]
                else:
                    _ask(agent, turn, record)
            except Exception as exc:  # noqa: BLE001 - reported as a failed turn
                record.error = f"{type(exc).__name__}: {exc}"[:300]
            record.seconds = round(time.perf_counter() - started, 2)
            record.calls = counter.calls - before[0]
            record.prompt_tokens = counter.prompt_tokens - before[1]
            record.completion_tokens = counter.completion_tokens - before[2]
            record.largest_prompt = counter.largest
            if turn.expect is not None:
                record.unknown = turn.expect.unknown
                if record.error is not None:
                    record.quality = 0.0
                    record.failed = ["the turn failed"]
            run.turns.append(record)
        agent.close()
    return run


def check_tools(scenarios: Iterable[Scenario]) -> None:
    known = {*BUILTIN_TOOL_NAMES, SHOW_FILE}
    for scenario in scenarios:
        unknown = set(scenario.tools) - known
        if unknown:
            raise ValueError(
                f"scenario {scenario.id}: unknown tool(s) {', '.join(sorted(unknown))}; "
                f"choose from {', '.join(sorted(known))}"
            )


def run_suite(
    scenarios: list[Scenario],
    agent_options: dict[str, Any] | None = None,
    *,
    repeats: int = 1,
    make_agent: Callable[..., Agent] = Agent,
    on_run: Callable[[ScenarioRun], None] | None = None,
) -> list[ScenarioRun]:
    """Run every scenario ``repeats`` times. Models sample, so one run says little."""
    check_tools(scenarios)
    runs = []
    for repeat in range(1, repeats + 1):
        for scenario in scenarios:
            run = run_scenario(scenario, agent_options, repeat=repeat, make_agent=make_agent)
            runs.append(run)
            if on_run is not None:
                on_run(run)
    return runs
