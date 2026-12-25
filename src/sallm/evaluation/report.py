"""Totals of an evaluation, and the difference between two of them."""

from __future__ import annotations

from typing import Any

from .runner import ScenarioRun


def _mean(values) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def summarize_runs(runs: list[ScenarioRun]) -> dict[str, Any]:
    """Totals over all runs. Shares are between 0 and 1; None means nothing to measure."""
    turns = [t for r in runs for t in r.turns]
    asked = [t for t in turns if t.kind == "ask"]
    checked = [t for t in turns if t.quality is not None]
    answerable = [t for t in checked if not t.unknown]
    unknown = [t for t in checked if t.unknown]
    sourced = [t for t in checked if t.source is not None]
    by_tag: dict[str, list[float]] = {}
    questions: dict[str, list[float]] = {}
    for run in runs:
        for turn in run.turns:
            if turn.quality is None:
                continue
            questions.setdefault(f"{run.scenario}#{turn.number}", []).append(turn.quality)
            for tag in run.tags:
                by_tag.setdefault(tag, []).append(turn.quality)
    return {
        "questions": len(checked),
        "score": _mean(t.quality for t in checked),
        "right": _mean(t.quality == 1.0 for t in checked),
        "false_denials": _mean(t.false_denial for t in answerable),
        "invented": _mean(t.invented for t in unknown),
        "source_found": _mean(t.source != "missing" for t in sourced),
        "calls_per_turn": _mean(t.calls for t in asked),
        "prompt_tokens_per_turn": _mean(t.prompt_tokens for t in asked),
        "completion_tokens_per_turn": _mean(t.completion_tokens for t in asked),
        "seconds_per_turn": _mean(t.seconds for t in asked),
        "errors": sum(t.error is not None for t in turns),
        "warnings": sum(len(t.warnings) for t in turns),
        "by_tag": {tag: _mean(values) for tag, values in sorted(by_tag.items())},
        "by_question": {key: _mean(values) for key, values in questions.items()},
    }


def compare(now: dict, before: dict) -> dict[str, Any]:
    """Differences between two summaries, on the questions both of them asked."""
    a, b = before["by_question"], now["by_question"]
    shared = [key for key in b if key in a]
    changed = {key: (a[key], b[key]) for key in shared if a[key] != b[key]}
    return {
        "shared": len(shared),
        "score": (_mean(a[k] for k in shared), _mean(b[k] for k in shared)),
        "better": {k: v for k, v in changed.items() if v[1] > v[0]},
        "worse": {k: v for k, v in changed.items() if v[1] < v[0]},
        "not_compared": sorted(set(a) ^ set(b)),
    }
