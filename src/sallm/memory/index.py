"""Index SQLite chunks into a VectorStore (idempotent, rebuildable)."""

from __future__ import annotations

import hashlib

from sallm.state import SessionRepository, StoredChunk

from .gates import MemoryGate, PassThroughGate
from .types import Embedder, VectorRecord, VectorStore

# Chunks embedded and written together; an error keeps the batches before it.
_BATCH = 32


def chunk_id(session_id: str, text: str) -> str:
    return hashlib.sha256(f"{session_id}\n{text}".encode("utf-8")).hexdigest()


class MemoryIndexer:
    """Write canonical chunks to SQLite, then upsert embeddings into VectorStore."""

    def __init__(
        self,
        repo: SessionRepository,
        store: VectorStore,
        embedder: Embedder,
        *,
        gate: MemoryGate | None = None,
    ):
        self.repo = repo
        self.store = store
        self.embedder = embedder
        self.gate: MemoryGate = gate if gate is not None else PassThroughGate()
        self.last_gated = 0
        # True: only write SQLite rows and leave the vectors for flush_unindexed. The Agent
        # sets it for the rest of a turn once the embedder or the store has failed.
        self.paused = False

    def add_text(
        self,
        session_id: str,
        text: str,
        *,
        chunks: list[str],
        source_message_id: int | None = None,
        kind: str = "raw",
        metadata: dict | None = None,
    ) -> list[StoredChunk]:
        """Store chunks, then index them.

        Every chunk is in SQLite before the first embedding call, so an embedder or store
        error (raised to the caller) loses nothing: flush_unindexed picks the rows up later.
        """
        stored: list[StoredChunk] = []
        gated = 0
        for piece in chunks:
            if not self.gate.accept(piece, kind=kind):
                gated += 1
                continue
            row = self.repo.add_chunk(
                session_id,
                chunk_id=chunk_id(session_id, piece),
                text=piece,
                source_message_id=source_message_id,
                kind=kind,
            )
            if row is not None:
                stored.append(row)
        self.last_gated = gated
        if not self.paused:
            todo = {r.id: r for r in stored if not r.indexed}  # equal chunks share one row
            self._index_rows(session_id, list(todo.values()), metadata)
        return stored

    def flush_unindexed(self, session_id: str) -> int:
        """Index chunks that were stored but never indexed (crash or embedder outage)."""
        return self._index_rows(session_id, self.repo.unindexed_chunks(session_id))

    def remove(self, session_id: str, chunk_ids: list[str]) -> int:
        """Delete chunks of a session from the index and from SQLite.

        The index comes first: when that fails, nothing is gone and the caller can try again.
        """
        if not chunk_ids:
            return 0
        delete = getattr(self.store, "delete", None)
        if delete is not None:
            delete(chunk_ids)
            return self.repo.delete_chunks(chunk_ids)
        # Not part of the VectorStore contract: build the session's index again without them.
        self.store.delete_session(session_id)
        self.repo.mark_unindexed(session_id)
        count = self.repo.delete_chunks(chunk_ids)
        self.flush_unindexed(session_id)
        return count

    def rebuild(self, session_id: str) -> int:
        """Drop session vectors and re-index every SQLite chunk."""
        self.store.delete_session(session_id)
        self.repo.mark_unindexed(session_id)  # an error below leaves them for flush_unindexed
        return self.flush_unindexed(session_id)

    def _index_rows(
        self, session_id: str, rows: list[StoredChunk], metadata: dict | None = None
    ) -> int:
        for start in range(0, len(rows), _BATCH):
            records = [
                VectorRecord(
                    id=row.id,
                    text=row.text,
                    vector=self.embedder.embed(row.text),
                    session_id=session_id,
                    source_id=str(row.source_message_id)
                    if row.source_message_id is not None
                    else None,
                    metadata=self._chunk_metadata(
                        session_id, row.kind, row.text, row.source_message_id, metadata
                    ),
                )
                for row in rows[start : start + _BATCH]
            ]
            self.store.upsert(records)
            for rec in records:
                self.repo.mark_indexed(rec.id)
        return len(rows)

    def _chunk_metadata(
        self,
        session_id: str,
        kind: str,
        text: str,
        source_message_id: int | None,
        extra: dict | None,
    ) -> dict:
        meta = {"kind": kind}
        if extra:
            meta.update(extra)
        if kind == "image" and meta.get("modality") != "image":
            finder = getattr(self.repo, "find_attachment_by_caption", None)
            att = (
                finder(session_id, text, message_id=source_message_id)
                if finder is not None
                else None
            )
            if att is not None:
                meta.update(
                    {
                        "modality": "image",
                        "attachment_id": att.id,
                        "path": att.path,
                        "mime": att.mime,
                        "filename": att.filename,
                    }
                )
        return meta
