"""Comparing short texts: the same fact, a repeat of another passage, shared words."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"\w+(?:[-./:@]\w+)*")
_ARTICLES = frozenset({"a", "an", "the"})
# Words that say nothing about what a fact is about.
_COMMON = frozenset(
    "and are but can does for from had has have her his its not our that their then "
    "there this use used user uses was were what when which who will with you your".split()
)


# Words a model adds when it reports a change.
_FILLER = frozenset({"now", "currently", "been", "updated", "changed"})


def text_key(text: str) -> tuple[str, ...]:
    """Words in order, without case, punctuation or articles.

    Two texts with the same key say the same thing. It is strict on purpose: "port 8080" and
    "port 8081", or "Ann manages Bob" and "Bob manages Ann", must never count as repeats.
    """
    return tuple(t for t in _TOKEN_RE.findall((text or "").casefold()) if t not in _ARTICLES)


def contains_key(outer: tuple[str, ...], inner: tuple[str, ...]) -> bool:
    """True when ``inner`` appears in ``outer`` as one run of words."""
    n = len(inner)
    if not n or n > len(outer):
        return False
    first = inner[0]
    return any(
        outer[i] == first and outer[i : i + n] == inner for i in range(len(outer) - n + 1)
    )


def topic_words(text: str) -> set[str]:
    """Words that can show two texts are about the same thing."""
    return {
        t
        for t in text_key(text)
        if len(t) >= 3 and t not in _COMMON and not any(c.isdigit() for c in t)
    }


def value_words(text: str) -> set[str]:
    """Words that can carry what changed: numbers, names and "not", but no filler."""
    return {
        t
        for t in text_key(text)
        if any(c.isdigit() for c in t)
        or (len(t) >= 3 and (t == "not" or t not in _COMMON) and t not in _FILLER)
    }
