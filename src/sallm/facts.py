"""Storing extracted facts: once each, with corrections replacing what they correct."""

from __future__ import annotations

from dataclasses import dataclass, field

from .control import CorrectionChecker, ExtractedFact
from .memory.index import MemoryIndexer, chunk_id
from .memory.text import text_key, topic_words, value_words
from .state import SessionRepository, StoredFact

#: Stored facts one new fact is compared with, and comparisons made per extraction.
MAX_RELATED = 5
MAX_CHECKS = 4


@dataclass
class FactWrite:
    """What :func:`store_facts` did."""

    texts: list[str] = field(default_factory=list)  # newly stored
    repeated: int = 0  # already known; the new source was added to the known fact
    replaced: int = 0  # older facts now marked as corrected
    checks: list[dict] = field(default_factory=list)  # LLM results of the correction checks
    error: Exception | None = None  # indexing or a check failed; the facts are stored


def _related(new: ExtractedFact, known: list[StoredFact]) -> list[StoredFact]:
    """Earlier facts that share a topic word with ``new``, closest first."""
    words = topic_words(new.text)
    scored = [
        (len(words & topic_words(old.text)), old.id, old)
        for old in known
        if max(old.source_message_ids, default=0) < max(new.source_message_ids)
    ]
    scored.sort(key=lambda item: item[:2], reverse=True)
    return [old for shared, _, old in scored if shared][:MAX_RELATED]


def _user_said_it(new: ExtractedFact, old: StoredFact, user_words: set[str]) -> bool:
    """Whether what ``new`` changes about ``old`` is in the user's own words.

    The cited messages do not tell: models often cite only the assistant's confirmation, or
    cite the question along with an answer the user never gave.
    """
    changed = value_words(new.text) - value_words(old.text)
    return 2 * len(changed & user_words) >= max(1, len(changed))


def _newest(fact: StoredFact, facts: dict[int, StoredFact]) -> StoredFact | None:
    """The current fact at the end of a chain of corrections; None if it was forgotten."""
    found: StoredFact | None = fact
    while found is not None and found.replaced_by is not None:
        found = facts.get(found.replaced_by)
    return found


def store_facts(
    repo: SessionRepository,
    indexer: MemoryIndexer,
    session_id: str,
    facts: list[ExtractedFact],
    *,
    kind: str,
    checker: CorrectionChecker | None = None,
    user_text: str = "",
    origin: str | None = None,
) -> FactWrite:
    """Write facts to SQLite and the index. Errors are returned, not raised.

    With a ``checker``, a fact can replace an older one if ``user_text``, what the user wrote
    in the turns being read, contains the change. ``origin`` is the session the facts come from,
    when ``session_id`` is a shared memory.
    """
    out = FactWrite()
    everything = {f.id: f for f in repo.list_facts(session_id, include_replaced=True)}
    current = {i: f for i, f in everything.items() if f.replaced_by is None}
    corrected = [
        (value_words(f.text), newest)
        for f in everything.values()
        if f.replaced_by is not None and (newest := _newest(f, everything)) is not None
    ]
    by_key = {text_key(f.text): f for f in current.values()}
    user_words = value_words(user_text)
    for fact in facts:
        key = text_key(fact.text)
        known = by_key.get(key)
        if known is not None:
            repo.add_fact_sources(known.id, fact.source_message_ids)
            out.repeated += 1
            continue
        if checker is not None and any(
            value_words(fact.text) == words and not _user_said_it(fact, newest, user_words)
            for words, newest in corrected
        ):
            continue  # the agent repeated what the user has corrected
        outdated: list[StoredFact] = []
        if checker is not None:
            related = [
                f
                for f in _related(fact, list(current.values()))
                if _user_said_it(fact, f, user_words)
            ]
            # A fact is often stored in several wordings, as when the agent repeated it in an
            # answer. Ask until none is left, or the other wordings stay current.
            while related and len(out.checks) < MAX_CHECKS:
                try:
                    index, result = checker.outdated(fact.text, [f.text for f in related])
                except Exception as exc:  # noqa: BLE001 - keep the remaining facts
                    out.error = exc
                    checker = None
                    break
                out.checks.append(result)
                if index is None:
                    break
                outdated.append(related.pop(index))
        stored = repo.add_derived(
            session_id, fact.text, fact.source_message_ids, origin=origin
        )
        if stored is None:
            continue
        for old in outdated:
            repo.replace_fact(old.id, stored.id)
            current.pop(old.id)
            by_key.pop(text_key(old.text), None)
            out.replaced += 1
        current[stored.id] = stored
        by_key[key] = stored
        out.texts.append(stored.text)
        try:
            indexer.add_text(
                session_id,
                stored.text,
                chunks=[stored.text],
                source_message_id=fact.source_message_ids[0],
                kind=kind,
            )
        except Exception as exc:  # noqa: BLE001 - the row is kept; flush_unindexed retries
            out.error = exc
            indexer.paused = True
    return out


@dataclass(frozen=True)
class Replaced:
    """Corrected facts, as retrieval needs them."""

    chunk_ids: frozenset[str] = frozenset()  # their vectors: never retrieved
    by_message: dict[int, list[str]] = field(default_factory=dict)  # message id -> newer facts


def replaced_facts(repo: SessionRepository, session_id: str) -> Replaced:
    facts = repo.list_facts(session_id, include_replaced=True)
    if not any(f.replaced_by is not None for f in facts):
        return Replaced()
    by_id = {f.id: f for f in facts}
    # A fact that became true again has a current row with the same text.
    current = {f.text for f in facts if f.replaced_by is None}
    ids = set()
    by_message: dict[int, list[str]] = {}
    turns: dict[str, dict[int, tuple[int, str]]] = {}
    for fact in facts:
        if fact.replaced_by is None or fact.text in current:
            continue
        ids.add(chunk_id(session_id, fact.text))
        newest = _newest(fact, by_id)
        if newest is None:
            continue
        sources = set(fact.source_message_ids)
        said_in = fact.origin or session_id  # shared facts live apart from their messages
        if said_in not in turns:
            turns[said_in] = _user_messages(repo, said_in)
        # Models often cite only the agent's confirmation. The user's message of that turn is
        # out of date too if it has the old value.
        old_values = value_words(fact.text) - value_words(newest.text)
        for message_id in fact.source_message_ids:
            asked = turns[said_in].get(message_id)
            if asked is not None and old_values & value_words(asked[1]):
                sources.add(asked[0])
        for message_id in sorted(sources):
            texts = by_message.setdefault(message_id, [])
            if newest.text not in texts:
                texts.append(newest.text)
    return Replaced(frozenset(ids), by_message)


def _user_messages(repo: SessionRepository, session_id: str) -> dict[int, tuple[int, str]]:
    """Id of each reply -> id and text of the user message it answers."""
    out: dict[int, tuple[int, str]] = {}
    asked: tuple[int, str] | None = None
    for message in repo.list_messages(session_id):
        if (message.kind or "chat") != "chat":
            continue
        if message.role == "user":
            asked = (message.id, message.content)
        elif asked is not None:
            out[message.id] = asked
    return out
