"""Scoring one answer: plain text checks, no judge model."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .scenarios import Expectation

# "I don't know", in the ways small models say it, in English and Italian.
_DECLINES_RE = re.compile(
    r"("
    r"\b(?:do|does|did|have|has|had|was|were|is|are|am|can|could)(?:n['’]t| not| never) "
    r"(?:\w+ ){0,3}?(?:know|have|contain|mention|see|find|include|specif|state|provide|record"
    r"|recall|remember|told|tell|given|said|say|shared|determine|available|aware|listed|recorded)"
    r"|\bcannot (?:\w+ )?(?:know|find|determine|tell|see|recall|answer|provide|access)"
    r"|\bno (?:\w+ ){0,3}?(?:information|mention|record|details?|memory|data|reference|figures?|entry)\b"
    # "there's no budget figure", "nothing in the notes mentions it"
    r"|\bthere(?:'s| is) nothing\b"
    r"|\bnothing (?:\w+ ){0,6}?(?:mentions?|says?|states?|gives?|contains?|about)\b"
    r"|\b(?:unknown|not (?:mentioned|stated|specified|provided|given|known|available|recorded))\b"
    r"|\b(?:never|haven['’]t|hasn['’]t) (?:\w+ ){0,2}?(?:mention|told|said|shared|given|specif)"
    r"|\bunable to\b|\bimpossible to (?:state|determine|say)"
    r"|\bnon (?:\w+ ){0,3}?(?:so\b|conosco|dispongo|risulta|contiene|contengono|menzion|specific"
    r"|indica|fornit|dett[oa]|informazion|dettagli|disponibil|presente|sono in grado|ricordo)"
    r"|\bnon (?:c'è|ci sono|ho|trovo) (?:nulla|niente|alcun\w*|nessun\w*)\b"
    r"|\bnessun[ao']? ?(?:\w+ )?(?:informazion|dettagli|menzion|riferiment)"
    r")",
    re.IGNORECASE,
)


def _plain(text: str) -> str:
    text = (text or "").lower().replace("’", "'").replace("\u202f", " ").replace("\xa0", " ")
    text = re.sub(r"[*_`]", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # 1,234 -> 1234
    return re.sub(r"\s+", " ", text)


def contains_needle(text: str, needle: str) -> bool:
    """Whether ``needle`` is in ``text``, ignoring case, Markdown marks and line breaks.

    A number must stand alone: 42 is not in 1420.
    """
    pattern = re.escape(_plain(needle).strip())
    if not pattern:
        return False
    if needle.strip()[0].isdigit():
        pattern = r"(?<![\d.])" + pattern
    if needle.strip()[-1].isdigit():
        pattern += r"(?!\d|[.,]\d)"
    return re.search(pattern, _plain(text)) is not None


def declines(answer: str) -> bool:
    """Whether the answer says that something is not known."""
    return _DECLINES_RE.search(_plain(answer)) is not None


@dataclass(frozen=True)
class AnswerScore:
    quality: float  # share of the checks that passed, 0 to 1
    failed: tuple[str, ...] = ()
    false_denial: bool = False  # says it does not know something the session did say
    invented: bool = False  # gives an answer the session never held


def score_answer(
    expect: Expectation,
    answer: str,
    *,
    tools_ok: set[str] | frozenset[str] = frozenset(),
    tools_run: set[str] | frozenset[str] = frozenset(),
    skill: str | None = None,
) -> AnswerScore:
    checks: list[tuple[str, bool]] = []
    for options in expect.contains:
        found = any(contains_needle(answer, option) for option in options)
        checks.append((f"missing {' / '.join(options)}", found))
    for needle in expect.absent:
        checks.append((f"has {needle}", not contains_needle(answer, needle)))
    if expect.unknown:
        checks.append(("invented an answer", declines(answer)))
    if expect.tool:
        checks.append((f"{expect.tool} did not run", expect.tool in tools_ok))
    if expect.no_tool:
        checks.append((f"ran {', '.join(sorted(tools_run))}", not tools_run))
    if expect.skill:
        checks.append((f"skill is {skill}, not {expect.skill}", skill == expect.skill))
    failed = tuple(text for text, ok in checks if not ok)
    missing = any(text.startswith("missing") for text in failed)
    return AnswerScore(
        quality=(len(checks) - len(failed)) / len(checks) if checks else 1.0,
        failed=failed,
        false_denial=missing and declines(answer),
        invented=expect.unknown and not declines(answer),
    )
