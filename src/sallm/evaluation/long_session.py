"""A long scripted session, to see whether answers and cost hold up as it grows."""

from __future__ import annotations

import random
from typing import Any

from .runner import ScenarioRun, TurnRecord
from .scenarios import Expectation, Scenario, Turn

_PLACES = (
    "harbour office", "north mill", "tennis club", "print shop", "old library", "bakery",
    "boat shed", "music school", "garden centre", "cinema", "post office", "wine cellar",
    "bicycle store", "town archive", "pottery studio", "swimming hall", "chess club", "observatory",
    "fire station", "flower market", "ferry terminal", "stone quarry", "tea house", "toy museum",
    "weather station", "glass works", "horse stables", "radio tower", "seed bank", "clock tower",
)  # fmt: skip
_TELL = (
    "The door code of the {place} is {code}.",
    "For later: the {place} has the door code {code}.",
    "I just got the door code for the {place}, it is {code}.",
)
_CORRECT = "They changed the door code of the {place}. It is {code} now."
_ASK = "What is the door code of the {place}?"
_CHAT = (
    "Explain in two sentences how {topic} works.",
    "Give me three short tips about {topic}.",
    "What do people often get wrong about {topic}? Two sentences.",
    "I read a bit about {topic} this morning and liked it. What should I read next?",
)
_TOPICS = (
    "bread baking", "tide tables", "bee keeping", "rail signalling", "paper making", "compost",
    "sailing knots", "bird migration", "violin strings", "candle making", "map projections",
    "coffee roasting", "roof insulation", "cheese ageing", "chess openings", "photo exposure",
    "river locks", "wood joints", "sour dough", "star charts", "stone walls", "ink drawing",
    "watch repair", "soil acidity", "wind turbines", "book binding", "fog", "ice skating",
)  # fmt: skip


def long_scenario(turns: int, *, seed: int = 0) -> Scenario:
    """A session of ``turns`` turns: every fifth tells a door code or corrects one, every fifth
    asks for one that was told some time ago, and the rest is ordinary chat.

    All codes look alike, so the right one has to be found among more and more similar ones.
    """
    if turns < 20:
        raise ValueError("a long session needs at least 20 turns")
    rng = random.Random(seed)
    places = list(_PLACES)
    rng.shuffle(places)
    codes: dict[str, str] = {}
    told: dict[str, int] = {}
    old: dict[str, list[str]] = {}
    asked: dict[str, int] = {}
    script: list[Turn] = []
    numbers = rng.sample(range(1000, 9999), turns)
    for number in range(1, turns + 1):
        step = number % 5
        if step == 1:
            code = str(numbers.pop())
            # From time to time an older code changes instead.
            settled = [p for p in codes if number - told[p] > 10 and p not in old]
            if settled and (number % 25 == 1 or len(codes) == len(places)):
                place = rng.choice(settled)
                old[place] = [codes[place]]
                text = _CORRECT
            elif len(codes) < len(places):
                place = places[len(codes)]
                text = rng.choice(_TELL)
            else:
                script.append(Turn("ask", _CHAT[number % 4].format(topic=rng.choice(_TOPICS))))
                continue
            codes[place], told[place] = code, number
            script.append(Turn("ask", text.format(place=place, code=code)))
        elif step == 0 and number >= 10:
            # Seldom asked places first; every other time one that was told long ago.
            waiting = sorted(codes, key=lambda p: (asked.get(p, 0), told[p]))
            place = waiting[0] if number % 10 == 0 else rng.choice(waiting)
            asked[place] = number
            script.append(
                Turn(
                    "ask",
                    _ASK.format(place=place),
                    expect=Expectation(
                        contains=((codes[place],),),
                        absent=tuple(old.get(place, ())),
                        source=codes[place],
                    ),
                )
            )
        else:
            script.append(Turn("ask", _CHAT[number % 4].format(topic=rng.choice(_TOPICS))))
    return Scenario(
        id=f"long-session-{turns}",
        turns=tuple(script),
        description=f"{turns} turns; door codes told, changed and asked for between other talk.",
        tags=("long",),
    )


def _middle(values: list[float]) -> float | None:
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else None


def growth(runs: list[ScenarioRun], parts: int = 4) -> list[dict[str, Any]]:
    """The same numbers for each stretch of the session, to compare its start with its end."""
    length = max((len(run.turns) for run in runs), default=0)
    size = max(1, -(-length // parts))
    rows = []
    for start in range(0, length, size):
        turns: list[TurnRecord] = [t for run in runs for t in run.turns[start : start + size]]
        checked = [t for t in turns if t.quality is not None]
        sourced = [t for t in checked if t.source is not None]
        rows.append(
            {
                "turns": f"{start + 1}-{min(start + size, length)}",
                "questions": len(checked),
                "right": sum(t.quality == 1.0 for t in checked),
                "source_found": sum(t.source != "missing" for t in sourced),
                "from_memory": sum(t.source == "memory" for t in sourced),
                "largest_prompt": max((t.largest_prompt for t in turns), default=0),
                "median_seconds": _middle([t.seconds for t in turns]),
                "warnings": sum(len(t.warnings) for t in turns),
                "errors": sum(t.error is not None for t in turns),
            }
        )
    return rows
