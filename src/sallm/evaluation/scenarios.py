"""Scenario files: scripted sessions with what each answer must hold.

A scenario is one JSON object, see ``docs/evaluate.md``. Mistakes in a file are errors, so a
misspelled check never counts as passed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCENARIO_DIR = Path(__file__).parent / "scenarios"
#: Texts that scenarios of the same folder can use by name (``{"passage": "glass"}``).
PASSAGES_FILE = "_passages.json"


@dataclass(frozen=True)
class Expectation:
    """What to check about one answer. Every given part counts the same."""

    # Each item must be in the answer; a list means any one of its spellings.
    contains: tuple[tuple[str, ...], ...] = ()
    absent: tuple[str, ...] = ()
    # The session never said it: the right answer is that it is not known.
    unknown: bool = False
    tool: str | None = None  # must have run without an error
    no_tool: bool = False
    skill: str | None = None  # must be the active skill after the turn
    # Words of the message or fact that holds the answer. Not scored: it tells a retrieval
    # miss apart from a wrong answer.
    source: str | None = None


@dataclass(frozen=True)
class Turn:
    kind: str  # ask | remember | reopen
    text: str = ""
    label: str | None = None  # ``source`` of a remember turn
    expect: Expectation | None = None


@dataclass(frozen=True)
class Scenario:
    id: str
    turns: tuple[Turn, ...]
    description: str = ""
    tags: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()  # built-in tools, or ``show_file`` to read ``files``
    files: dict[str, str] = field(default_factory=dict)
    skills: tuple[dict, ...] = ()
    agent: dict[str, Any] = field(default_factory=dict)  # extra ``Agent`` arguments


def _check_keys(data: dict, allowed: set[str], where: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")


def _strings(value, where: str) -> tuple[str, ...]:
    items = [value] if isinstance(value, str) else list(value or [])
    if not all(isinstance(item, str) and item for item in items):
        raise ValueError(f"{where}: expected text or a list of texts")
    return tuple(items)


def build_text(value, passages: dict[str, str], where: str) -> str:
    """Text from a string, ``{"passage": name}``, ``{"repeat": line, "times": n}`` or a list
    of those. ``{i}`` in a repeated line is its number."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(build_text(item, passages, where) for item in value)
    if isinstance(value, dict) and set(value) == {"passage"}:
        if value["passage"] not in passages:
            raise ValueError(f"{where}: unknown passage {value['passage']!r}")
        return passages[value["passage"]]
    if isinstance(value, dict) and set(value) == {"repeat", "times"}:
        return "".join(
            value["repeat"].replace("{i}", str(i)) for i in range(1, int(value["times"]) + 1)
        )
    raise ValueError(f"{where}: cannot read text from {value!r}")


def _expectation(data: dict, where: str) -> Expectation:
    _check_keys(
        data, {"contains", "absent", "unknown", "tool", "no_tool", "skill", "source"}, where
    )
    contains = data.get("contains") or []
    if isinstance(contains, str):
        contains = [contains]
    out = Expectation(
        contains=tuple(_strings(item, where) for item in contains),
        absent=_strings(data.get("absent"), where),
        unknown=bool(data.get("unknown")),
        tool=data.get("tool"),
        no_tool=bool(data.get("no_tool")),
        skill=data.get("skill"),
        source=data.get("source"),
    )
    if out == Expectation(source=out.source):
        raise ValueError(f"{where}: nothing to check")
    if out.unknown and out.contains:
        raise ValueError(f"{where}: 'unknown' and 'contains' exclude each other")
    return out


def _turn(data: dict, passages: dict[str, str], where: str) -> Turn:
    if data.get("reopen"):
        _check_keys(data, {"reopen"}, where)
        return Turn(kind="reopen")
    if "remember" in data:
        _check_keys(data, {"remember", "label"}, where)
        text = build_text(data["remember"], passages, where)
        return Turn(kind="remember", text=text, label=data.get("label"))
    if "user" not in data:
        raise ValueError(f"{where}: needs one of user, remember or reopen")
    _check_keys(data, {"user", "expect"}, where)
    expect = data.get("expect")
    return Turn(
        kind="ask",
        text=build_text(data["user"], passages, where),
        expect=_expectation(expect, f"{where} expect") if expect is not None else None,
    )


def parse_scenario(data: dict, *, passages: dict[str, str] | None = None) -> Scenario:
    passages = passages or {}
    where = f"scenario {data.get('id') or '(no id)'}"
    _check_keys(
        data, {"id", "description", "tags", "tools", "files", "skills", "agent", "turns"}, where
    )
    if not data.get("id") or not data.get("turns"):
        raise ValueError(f"{where}: needs an id and turns")
    return Scenario(
        id=str(data["id"]),
        description=str(data.get("description") or ""),
        tags=_strings(data.get("tags"), where),
        tools=_strings(data.get("tools"), where),
        files={
            name: build_text(value, passages, f"{where} file {name}")
            for name, value in (data.get("files") or {}).items()
        },
        skills=tuple(data.get("skills") or ()),
        agent=dict(data.get("agent") or {}),
        turns=tuple(
            _turn(turn, passages, f"{where} turn {n}") for n, turn in enumerate(data["turns"], 1)
        ),
    )


def load_scenarios(path: str | Path) -> list[Scenario]:
    """The scenario in a ``.json`` file, or all of them in a folder."""
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    passages_file = folder / PASSAGES_FILE
    passages = (
        json.loads(passages_file.read_text(encoding="utf-8")) if passages_file.is_file() else {}
    )
    files = [path]
    if path.is_dir():
        files = sorted(p for p in path.glob("*.json") if not p.name.startswith("_"))
    scenarios = []
    for file in files:
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            scenarios.append(parse_scenario(data, passages=passages))
        except ValueError as exc:
            raise ValueError(f"{file.name}: {exc}") from exc
    if not scenarios:
        raise ValueError(f"no scenarios in {path}")
    ids = [s.id for s in scenarios]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two scenarios in {path} have the same id")
    return scenarios


def builtin_scenarios() -> list[Scenario]:
    return load_scenarios(SCENARIO_DIR)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def load_script(script: str | Path, expect: str | Path) -> Scenario:
    """A chat script (one message per line) with its expected answers.

    ``expect`` has one JSON object per line: ``question`` and ``contains``, or an optimizer
    case (``input.user`` and ``expected.contains``). As many as the script has questions are
    matched in order, otherwise by the text of the question.
    """
    script, expect = Path(script), Path(expect)
    lines = [ln.strip() for ln in script.read_text(encoding="utf-8").splitlines()]
    prompts = [ln for ln in lines if ln and not ln.startswith(("#", "/"))]
    cases = []
    for line in expect.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        question = data.get("question") or (data.get("input") or {}).get("user") or ""
        needles = data.get("contains") or (data.get("expected") or {}).get("contains") or []
        cases.append((question, needles))
    questions = [p for p in prompts if p.endswith("?")]
    if len(cases) == len(questions):
        wanted = {_norm(q): needles for q, (_, needles) in zip(questions, cases)}
    else:
        wanted = {_norm(q): needles for q, needles in cases}
    turns = []
    for prompt in prompts:
        needles = wanted.get(_norm(prompt))
        check = _expectation({"contains": needles}, script.name) if needles else None
        turns.append(Turn(kind="ask", text=prompt, expect=check))
    if not any(t.expect for t in turns):
        raise ValueError(f"no question in {script.name} has an expected answer in {expect.name}")
    return Scenario(id=script.stem, turns=tuple(turns), tags=("script",))
