"""Query pipeline: rewrite → HyDE → instruct → embed → search."""

from __future__ import annotations

from dataclasses import dataclass, field

from sallm.models import ModelProfile

from .config import RetrievalConfig
from .retrieval import DefaultQueryComposer
from .text import contains_key, text_key, value_words
from .types import VectorHit, VectorQuery


HYDE_INSTRUCTION = """Write a short factual passage that would answer the question.
Do not say you are hypothesizing. Passage only, 2-4 sentences.
Question: {query}
"""


class HyDE:
    """Hypothetical Document Embeddings — one short LLM call, then embed the passage."""

    def __init__(self, profile: ModelProfile, *, max_tokens: int = 128):
        self.profile = profile
        self.max_tokens = max_tokens

    def expand(self, query: str) -> tuple[str, dict]:
        from sallm.llm import complete
        from sallm.messages import user

        q = (query or "").strip()
        if not q:
            return "", {"content": ""}
        prompt = HYDE_INSTRUCTION.format(query=q)
        # The profile carries the API key, headers and timeout. A reasoning trace would use
        # up this small budget, so thinking stays off.
        kwargs = self.profile.complete_kwargs(max_tokens=self.max_tokens)
        kwargs["think"] = False
        result = complete(
            model=self.profile.model,
            messages=[user(prompt)],
            api_base=self.profile.api_base,
            **kwargs,
        )
        passage = (result.get("content") or "").strip()
        return passage, result


@dataclass(frozen=True)
class RetrieveResult:
    hits: list[VectorHit]
    query_text: str
    embed_text: str
    search_text: str
    hyde_result: dict | None = None
    # Candidates left out: ``{"id", "reason"}`` with reason low_similarity | repeat | replaced.
    skipped: list[dict] = field(default_factory=list)
    # The next best hits: they take the place of hits that turn out to be in the prompt already.
    spares: list[VectorHit] = field(default_factory=list)


# Candidates fetched per hit wanted, so there are others when some are left out.
_OVERFETCH = 3


# A message up to this many characters can stand for the facts extracted from it.
_SHORT_MESSAGE = 600
_FACT_KINDS = frozenset({"derived", "fact"})


def _says_it(message: VectorHit, fact: VectorHit) -> bool:
    """Whether ``message`` is the short source of ``fact`` and has all of its words."""
    if not fact.source_id or message.source_id != fact.source_id:
        return False
    if (fact.metadata or {}).get("kind") not in _FACT_KINDS:
        return False
    if (message.metadata or {}).get("kind") != "raw" or len(message.text) > _SHORT_MESSAGE:
        return False
    words = value_words(fact.text)
    return bool(words) and words <= value_words(message.text)


def select_hits(
    hits: list[VectorHit],
    top_k: int,
    *,
    min_similarity: float | None = None,
    exclude_ids: frozenset[str] | set[str] = frozenset(),
) -> tuple[list[VectorHit], list[dict]]:
    """The ``top_k`` best hits that are related to the query and not repeats of a better one.

    A fact and the short message it came from share one place: the message has it all.
    Images are kept whatever their score: "the diagram from before" barely resembles a caption.
    """
    kept: list[VectorHit] = []
    keys: list[tuple[str, ...]] = []
    skipped: list[dict] = []
    for hit in hits:
        if len(kept) >= top_k:
            break
        image = (hit.metadata or {}).get("modality") == "image"
        key = text_key(hit.text)
        reason = ""
        if hit.id in exclude_ids:
            reason = "replaced"
        elif (
            not image
            and min_similarity is not None
            and hit.similarity is not None
            and hit.similarity < min_similarity
        ):
            reason = "low_similarity"
        elif not image and (
            any(contains_key(other, key) for other in keys)
            or any(_says_it(other, hit) for other in kept)
        ):
            reason = "repeat"
        if reason:
            skipped.append({"id": hit.id, "reason": reason})
            continue
        facts = [i for i, other in enumerate(kept) if _says_it(hit, other)]
        if facts:
            skipped.extend({"id": kept[i].id, "reason": "repeat"} for i in facts)
            kept[facts[0]], keys[facts[0]] = hit, key
            for i in reversed(facts[1:]):
                del kept[i], keys[i]
            continue
        kept.append(hit)
        keys.append(key)
    return kept, skipped


def retrieve_hits(
    *,
    store,
    embedder,
    composer: DefaultQueryComposer,
    session_id: str,
    user_text: str,
    goal: str,
    config: RetrievalConfig,
    top_k: int,
    retrieval_query: str = "",
    hyde: HyDE | None = None,
    min_similarity: float | None = None,
    exclude_ids: frozenset[str] | set[str] = frozenset(),
    shared_session: str | None = None,
) -> RetrieveResult:
    """Rewrite → optional HyDE → instruct wrap → embed → dense/hybrid search."""
    q = (user_text or "").strip()
    if config.use_rewrite and (retrieval_query or "").strip():
        q = retrieval_query.strip()
    if not q and (goal or "").strip():
        q = goal.strip()
    if not q:
        return RetrieveResult(
            hits=[], query_text="", embed_text="", search_text="", hyde_result=None
        )

    search_text = q
    embed_source = q
    hyde_result = None
    if config.use_hyde and hyde is not None:
        passage, hyde_result = hyde.expand(q)
        if passage.strip():
            embed_source = passage.strip()

    mode = "instruct" if config.use_instruct else "raw"
    composed = composer.compose(embed_source, goal=goal, mode=mode)
    vector = embedder.embed(composed)
    found: list[VectorHit] = []
    for place in (session_id, shared_session):
        if place is not None:
            found += store.search(
                VectorQuery(
                    vector=vector,
                    k=top_k * _OVERFETCH,
                    session_id=place,
                    text=search_text if config.search_mode == "hybrid" else None,
                    mode=config.search_mode,
                )
            )
    if shared_session is not None:
        found.sort(key=lambda hit: hit.score, reverse=True)
    hits, skipped = select_hits(
        found, 2 * top_k, min_similarity=min_similarity, exclude_ids=exclude_ids
    )
    return RetrieveResult(
        hits=hits[:top_k],
        spares=hits[top_k:],
        query_text=q,
        embed_text=composed,
        search_text=search_text,
        hyde_result=hyde_result,
        skipped=skipped,
    )
