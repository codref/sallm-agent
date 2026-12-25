"""Types of the plain dicts that ``Agent.ask`` and ``Agent.remember`` return."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class ToolCallRecord(TypedDict):
    action: str
    action_input: str
    observation: str
    intermediate: bool
    returncode: int
    #: ``before_tool`` did not allow it.
    refused: bool
    cut_chars: int
    elapsed_ms: float


class TurnStep(TypedDict, total=False):
    kind: Literal["action", "nudge", "rejected", "final"]
    raw: str
    reasoning: str | None
    metrics: dict[str, Any]
    #: Of an ``action``.
    commands: list[list[str]]
    tool_calls: list[ToolCallRecord]
    observation: str
    intermediate: bool
    #: Of a ``rejected`` reply.
    nudge: str
    #: Of the ``final`` one.
    answer: str


class SkillFrameRecord(TypedDict):
    skill: str
    depth: int
    note: str


class _TurnResult(TypedDict):
    answer: str
    steps: list[TurnStep]
    metrics: dict[str, Any]
    #: ``ContextReceipt.as_dict()``; None without ``state_path``.
    receipt: dict[str, Any] | None
    goal: str
    stack: list[SkillFrameRecord]
    warnings: list[str]


class TurnResult(_TurnResult, total=False):
    """What ``Agent.ask`` returns."""

    #: Only if the turn stopped early: ``max_steps``.
    stopped: str


class RememberResult(TypedDict):
    """What ``Agent.remember`` returns."""

    message_id: int
    facts: int
    fact_texts: list[str]
    repeated: int
    raw_chunks: int
    gated: int
    parts: int
    skipped_chars: int
    source: str | None
    usage: dict[str, Any]
    warnings: list[str]
