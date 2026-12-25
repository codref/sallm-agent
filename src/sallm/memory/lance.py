"""LanceDB VectorStore — all similarity ranking stays inside Lance."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from .types import VectorHit, VectorQuery, VectorRecord

logger = logging.getLogger(__name__)

TABLE_NAME = "chunks"


def _dump_metadata(meta: dict | None) -> str:
    """JSON so new keys do not change the Lance column schema."""
    return json.dumps(dict(meta or {}), ensure_ascii=False, sort_keys=True)


def _load_metadata(value) -> dict:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}
    if isinstance(value, dict):
        return dict(value)
    return {}


def _cosine(a, b) -> float | None:
    if a is None or b is None or len(a) != len(b):
        return None
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    if not norm:
        return None
    return float(sum(x * y for x, y in zip(a, b)) / norm)


class LanceVectorStore:
    """Default vector backend. Rebuildable from SQLite MemoryChunk rows."""

    def __init__(self, path: str | Path, *, dimensions: int = 1024):
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.dimensions = dimensions
        self._db = None
        self._fts_ready = False

    def _connect(self):
        import lancedb

        if self._db is None:
            self._db = lancedb.connect(str(self.path))
        return self._db

    def _table_names(self) -> list[str]:
        db = self._connect()
        if hasattr(db, "list_tables"):
            result = db.list_tables()
            if isinstance(result, list):
                return list(result)
            return list(getattr(result, "tables", result) or [])
        return list(db.table_names())

    def _table(self):
        db = self._connect()
        if TABLE_NAME not in self._table_names():
            return None
        return db.open_table(TABLE_NAME)

    def _validate(self, vector: list[float]):
        if len(vector) != self.dimensions:
            raise ValueError(
                f"vector length {len(vector)} != dimensions {self.dimensions}"
            )

    def _ensure_fts(self, table) -> None:
        """Create BM25 FTS index on ``text`` once (lazy; dense users never pay)."""
        if self._fts_ready:
            return
        try:
            from lancedb.index import FTS

            table.create_index("text", config=FTS())
        except Exception:
            try:
                table.create_fts_index("text", replace=False)
            except Exception:
                try:
                    table.create_fts_index("text")
                except Exception:
                    logger.warning("no full-text index: hybrid search is dense only", exc_info=True)
        self._fts_ready = True

    def upsert(self, records: list[VectorRecord]) -> None:
        if not records:
            return
        rows = []
        for r in records:
            self._validate(r.vector)
            rows.append(
                {
                    "id": r.id,
                    "text": r.text,
                    "vector": list(r.vector),
                    "session_id": r.session_id or "",
                    "source_id": r.source_id or "",
                    "metadata": _dump_metadata(r.metadata),
                }
            )
        db = self._connect()
        table = self._table()
        if table is None:
            db.create_table(TABLE_NAME, data=rows)
            self._fts_ready = False
            return
        table = self._ensure_json_metadata(table)
        if table is None:
            db.create_table(TABLE_NAME, data=rows)
            self._fts_ready = False
            return
        # Idempotent: delete existing ids then add (Lance has no native upsert).
        ids = [str(r["id"]) for r in rows]
        # Escape single quotes for Lance SQL filter.
        quoted = ", ".join("'" + i.replace("'", "''") + "'" for i in ids)
        try:
            table.delete(f"id IN ({quoted})")
        except Exception:
            logger.warning("could not delete old rows before adding them again", exc_info=True)
        table.add(rows)
        # New rows invalidate a prior FTS index; rebuild lazily on next hybrid search.
        self._fts_ready = False

    def _where_clauses(self, query: VectorQuery) -> list[str]:
        clauses = []
        if query.session_id is not None:
            safe = query.session_id.replace("'", "''")
            clauses.append(f"session_id = '{safe}'")
        if query.source_ids:
            quoted = ", ".join(
                "'" + s.replace("'", "''") + "'" for s in query.source_ids
            )
            clauses.append(f"source_id IN ({quoted})")
        return clauses

    @staticmethod
    def _hit_score(row: dict) -> float:
        # Hybrid/RRF often exposes _relevance_score; dense uses _distance.
        if row.get("_relevance_score") is not None:
            return float(row["_relevance_score"])
        if row.get("_score") is not None:
            return float(row["_score"])
        dist = row.get("_distance")
        return -float(dist) if dist is not None else 0.0

    def search(self, query: VectorQuery) -> list[VectorHit]:
        if query.k < 1:
            return []
        self._validate(query.vector)
        table = self._table()
        if table is None or table.count_rows() == 0:
            return []

        mode = (query.mode or "dense").strip().lower()
        limit = max(query.k * 4, query.k)
        clauses = self._where_clauses(query)

        if mode == "hybrid" and (query.text or "").strip():
            self._ensure_fts(table)
            text_q = (query.text or "").strip()
            try:
                search = (
                    table.search(query_type="hybrid")
                    .text(text_q)
                    .vector(query.vector)
                    .limit(limit)
                )
                try:
                    from lancedb.rerankers import RRFReranker

                    search = search.rerank(RRFReranker())
                except Exception:
                    logger.warning("RRF reranking unavailable", exc_info=True)
            except Exception:
                # Fall back to dense if hybrid/FTS is unavailable.
                logger.warning("hybrid search failed; using dense search", exc_info=True)
                search = table.search(query.vector).limit(limit)
        else:
            search = table.search(query.vector).limit(limit)

        if clauses:
            search = search.where(" AND ".join(clauses), prefilter=True)
        rows = search.to_list()
        hits: list[VectorHit] = []
        seen = set()
        for row in rows:
            rid = row.get("id") or ""
            text = row.get("text") or ""
            if not text or rid in seen:
                continue
            seen.add(rid)
            hits.append(
                VectorHit(
                    id=rid,
                    text=text,
                    score=self._hit_score(row),
                    session_id=row.get("session_id") or "",
                    source_id=row.get("source_id") or None,
                    metadata=_load_metadata(row.get("metadata")),
                    similarity=_cosine(query.vector, row.get("vector")),
                )
            )
            if len(hits) >= query.k:
                break
        return hits

    def delete(self, ids: list[str]) -> None:
        """Remove single rows. Lance keeps older versions of its files, so this is no wipe."""
        table = self._table()
        if table is None or not ids:
            return
        quoted = ", ".join("'" + i.replace("'", "''") + "'" for i in ids)
        table.delete(f"id IN ({quoted})")

    def delete_session(self, session_id: str) -> None:
        table = self._table()
        if table is None:
            return
        safe = session_id.replace("'", "''")
        try:
            table.delete(f"session_id = '{safe}'")
        except Exception:
            # Rebuild without that session if delete filter fails.
            logger.warning("delete by session failed; rewriting the table", exc_info=True)
            rows = table.to_pandas().to_dict(orient="records")
            keep = [r for r in rows if r.get("session_id") != session_id]
            db = self._connect()
            db.drop_table(TABLE_NAME)
            if keep:
                db.create_table(TABLE_NAME, data=keep)
            self._fts_ready = False

    def _ensure_json_metadata(self, table):
        """Rewrite a struct ``metadata`` column into a JSON string.

        Tables created before image captions only have the keys of the first
        chunk. Adding ``attachment_id`` then fails with a schema error.
        """
        import pyarrow as pa

        field = table.schema.field("metadata")
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            return table
        converted = []
        for raw in table.to_arrow().to_pylist():
            vector = raw.get("vector")
            if hasattr(vector, "tolist"):
                vector = vector.tolist()
            converted.append(
                {
                    "id": raw.get("id") or "",
                    "text": raw.get("text") or "",
                    "vector": list(vector or []),
                    "session_id": raw.get("session_id") or "",
                    "source_id": raw.get("source_id") or "",
                    "metadata": _dump_metadata(_load_metadata(raw.get("metadata"))),
                }
            )
        db = self._connect()
        db.drop_table(TABLE_NAME)
        self._fts_ready = False
        if not converted:
            return None
        return db.create_table(TABLE_NAME, data=converted)

    def close(self) -> None:
        self._db = None
        self._fts_ready = False
