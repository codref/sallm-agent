"""Looking at, correcting and forgetting what an agent remembers."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .memory.index import chunk_id
from .memory.text import text_key
from .state import SHARED_PREFIX, SessionInfo, SessionRepository, StoredFact
from .state.folders import remove_session_folder

if TYPE_CHECKING:
    from .memory import MemoryIndexer

logger = logging.getLogger(__name__)

#: Folders beside the state file with one subfolder per session.
SESSION_AREAS = ("media", "tool_output")


@dataclass(frozen=True)
class Memory:
    """One remembered fact."""

    id: int
    text: str
    #: Ids of the messages it was taken from.
    messages: list[int]
    #: The session it comes from.
    session: str
    created_at: float
    #: Id of the memory that corrected this one; None while it is current.
    replaced_by: int | None = None
    #: Whether every session with the same ``shared_memory`` sees it.
    shared: bool = False


def _memory(fact: StoredFact) -> Memory:
    return Memory(
        id=fact.id,
        text=fact.text,
        messages=list(fact.source_message_ids),
        session=fact.origin,
        created_at=fact.created_at,
        replaced_by=fact.replaced_by,
        shared=fact.session_id.startswith(SHARED_PREFIX),
    )


def list_sessions(state_path: str | Path) -> list[SessionInfo]:
    """The sessions in a state file, last used first. Needs no model."""
    if not Path(state_path).is_file():
        return []
    repo = SessionRepository(state_path)
    try:
        return repo.list_sessions()
    finally:
        repo.close()


def _export(repo: SessionRepository, session_id: str, places: list[str], messages: bool) -> dict:
    facts = [f for place in places for f in repo.list_facts(place, include_replaced=True)]
    out: dict[str, Any] = {
        "session": session_id,
        "goal": repo.get_goal(session_id),
        "memories": [asdict(_memory(f)) for f in sorted(facts, key=lambda f: f.id)],
    }
    if messages:
        out["messages"] = [
            {"id": m.id, "role": m.role, "kind": m.kind, "text": m.content}
            for m in repo.list_messages(session_id)
        ]
    return out


def _delete(repo: SessionRepository, vectors: Any, session_id: str) -> bool:
    existed = repo.delete_session(session_id)
    if vectors is not None:
        vectors.delete_session(session_id)
    for area in SESSION_AREAS:
        remove_session_folder(repo.path.parent, area, session_id)
    return existed


def export_session(state_path: str | Path, session_id: str) -> dict[str, Any]:
    """Like :meth:`MemoryControls.export_memory`, without an agent."""
    repo = SessionRepository(state_path)
    try:
        return _export(repo, session_id, [session_id], True)
    finally:
        repo.close()


def delete_stored_session(
    state_path: str | Path, session_id: str, *, vector_path: str | Path | None = None
) -> bool:
    """Like :meth:`MemoryControls.delete_session`, without an agent, for the LanceDB index."""
    folder = Path(vector_path) if vector_path else Path(state_path).parent / "vectors"
    store = None
    if folder.is_dir():
        from .memory import LanceVectorStore

        store = LanceVectorStore(folder)
    repo = SessionRepository(state_path)
    try:
        return _delete(repo, store, session_id)
    finally:
        repo.close()
        if store is not None:
            store.close()


class MemoryControls:
    """The part of :class:`sallm.Agent` that manages stored memory. Needs ``state_path``."""

    repo: SessionRepository | None
    indexer: "MemoryIndexer | None"
    session_id: str
    shared_session: str | None
    vector_store: Any
    messages: list[dict]

    def _check_open(self) -> None:
        raise NotImplementedError

    def _load_transcript(self) -> None:
        raise NotImplementedError

    def _ensure_system(self) -> None:
        raise NotImplementedError

    def _stored(self) -> tuple[SessionRepository, "MemoryIndexer"]:
        self._check_open()
        if getattr(self, "_limit", None) is not None:
            raise RuntimeError("a turn is running; change memory between turns")
        if self.repo is None or self.indexer is None:
            raise RuntimeError("stored memory needs an Agent with state_path=...")
        return self.repo, self.indexer

    def _places(self) -> list[str]:
        return [self.session_id, *([self.shared_session] if self.shared_session else [])]

    def _fact(self, repo: SessionRepository, memory_id: int) -> StoredFact:
        fact = repo.get_fact(int(memory_id))
        if fact is None or fact.session_id not in self._places():
            raise KeyError(f"no memory {memory_id} in this session")
        return fact

    def memories(self, *, include_replaced: bool = False) -> list[Memory]:
        """What the agent remembers as facts, oldest first; shared ones included.

        ``include_replaced`` adds facts that the user has corrected since.
        """
        repo, _ = self._stored()
        facts = [
            fact
            for place in self._places()
            for fact in repo.list_facts(place, include_replaced=include_replaced)
        ]
        return [_memory(fact) for fact in sorted(facts, key=lambda f: f.id)]

    def correct_memory(self, memory_id: int, text: str) -> Memory:
        """Replace a memory by ``text``. The old one is kept in SQLite but not used any more."""
        repo, indexer = self._stored()
        old = self._fact(repo, memory_id)
        text = (text or "").strip()
        if not text:
            raise ValueError("the new text must not be empty")
        if old.replaced_by is not None:
            raise ValueError(f"memory {old.id} was already replaced by {old.replaced_by}")
        if text_key(text) == text_key(old.text):
            return _memory(old)
        place = old.session_id
        new = next(
            (f for f in repo.list_facts(place) if text_key(f.text) == text_key(text)), None
        ) or repo.add_derived(place, text, old.source_message_ids, origin=old.origin)
        assert new is not None
        repo.replace_fact(old.id, new.id)
        try:
            indexer.add_text(
                place,
                new.text,
                chunks=[new.text],
                source_message_id=new.source_message_ids[0] if new.source_message_ids else None,
                kind="derived",
            )
        except Exception:  # noqa: BLE001 - it is stored, and indexed on the next turn
            logger.warning("memory %s is not indexed yet", new.id, exc_info=True)
        return _memory(new)

    def forget_memory(self, memory_id: int, *, erase_messages: bool = False) -> dict[str, Any]:
        """Remove a memory, the older facts it had replaced, and the indexed text it came from.

        The messages themselves stay in the history, so the agent can still read it there while
        they are recent. With ``erase_messages`` their text, and the replies to them, are
        replaced by a note. A fact that says the same in other words is a memory of its own.

        Returns how many ``facts``, ``passages`` and ``messages`` were removed, and in
        ``still_in_messages`` the ids of the messages that keep the text.
        """
        repo, indexer = self._stored()
        fact = self._fact(repo, memory_id)
        place = fact.session_id
        everything = repo.list_facts(place, include_replaced=True)
        doomed = {fact.id: fact}
        while True:  # facts replaced by a doomed one, and by those, and so on
            older = [f for f in everything if f.replaced_by in doomed and f.id not in doomed]
            if not older:
                break
            doomed.update({f.id: f for f in older})
        sources = sorted({m for f in doomed.values() for m in f.source_message_ids})

        # What can be retrieved goes first: an error on the way leaves the fact listed, so that
        # it can be forgotten again.
        repo.cancel_extracts(sources)
        kept = {f.text for f in everything if f.id not in doomed}
        indexer.remove(
            place, [chunk_id(place, f.text) for f in doomed.values() if f.text not in kept]
        )
        removed = 0  # messages of a shared fact can belong to another session
        for session, chunk_ids in repo.chunks_of_messages(sources).items():
            removed += indexer.remove(session, chunk_ids)
        repo.delete_facts(list(doomed))
        erased: list[int] = []
        if erase_messages:
            erased = repo.erase_turns(sources)
            self.messages = []
            self._load_transcript()
            self._ensure_system()
        return {
            "facts": len(doomed),
            "passages": removed,
            "messages": len(erased),
            "still_in_messages": [m for m in sources if m not in erased],
        }

    def export_memory(self, *, include_messages: bool = True) -> dict[str, Any]:
        """Everything stored about this session, as plain data for ``json.dump``."""
        repo, _ = self._stored()
        return _export(repo, self.session_id, self._places(), include_messages)

    def sessions(self) -> list[SessionInfo]:
        """All sessions in the same state file, last used first."""
        repo, _ = self._stored()
        return repo.list_sessions()

    def delete_session(self, session_id: str) -> bool:
        """Delete another session with its memory and files. For the own one use ``clear()``.

        Facts it added to a shared memory stay there. Returns whether the session existed.
        """
        repo, _ = self._stored()
        if session_id in self._places():
            raise ValueError("this session is in use; clear() empties it")
        return _delete(repo, self.vector_store, session_id)
