"""Scripted sessions through the real ``Agent.ask``, scored (``sallm eval``)."""

from .long_session import growth, long_scenario
from .report import compare, summarize_runs
from .runner import ScenarioRun, TurnRecord, run_scenario, run_suite
from .scenarios import (
    Expectation,
    Scenario,
    Turn,
    builtin_scenarios,
    load_scenarios,
    load_script,
    parse_scenario,
)
from .scoring import contains_needle, declines, score_answer

__all__ = [
    "Expectation",
    "Scenario",
    "ScenarioRun",
    "Turn",
    "TurnRecord",
    "builtin_scenarios",
    "compare",
    "contains_needle",
    "declines",
    "growth",
    "load_scenarios",
    "load_script",
    "long_scenario",
    "parse_scenario",
    "run_scenario",
    "run_suite",
    "score_answer",
    "summarize_runs",
]
