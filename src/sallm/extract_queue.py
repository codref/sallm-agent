"""Deferred memory extract: run now, enqueue, or drain on miss/lazy."""

from __future__ import annotations

from typing import Callable

from . import metrics as metrics_mod
from .control import CorrectionChecker, MemoryExtractor
from .facts import store_facts
from .memory import MemoryIndexer
from .prompt import CompiledProfile
from .state import PendingExtractJob, SessionRepository, StoredMessage

EXTRACT_MODES = frozenset({"waterfall", "queue"})

#: Extraction window: the newest chat messages (tool calls, tool results and
#: nudges are left out) and how much of each the extractor reads.
EXTRACT_WINDOW = 6
EXTRACT_CLIP_CHARS = 1500
#: Turns read by one extraction call, and the least context shown before them.
EXTRACT_BATCH_TURNS = 3
EXTRACT_CONTEXT = 2


def normalize_extract_mode(mode: str | None) -> str:
    m = (mode or "waterfall").strip().lower() or "waterfall"
    if m not in EXTRACT_MODES:
        raise ValueError(
            f"unknown extract mode {mode!r}; choose from {', '.join(sorted(EXTRACT_MODES))}"
        )
    return m


def should_miss_flush(
    retrieval_query: str,
    hits: list | None,
    pending_count: int,
) -> bool:
    """True when a recall-shaped retrieve returned nothing but extracts are pending."""
    if pending_count <= 0:
        return False
    if not (retrieval_query or "").strip():
        return False
    return not (hits or [])


class ExtractScheduler:
    """Owns extract LLM + derived index; optional SQLite-backed deferral."""

    def __init__(
        self,
        *,
        repo: SessionRepository,
        extractor: MemoryExtractor,
        indexer: MemoryIndexer,
        session_id: str,
        mode: str = "waterfall",
        model: str = "",
        compiled_profile: CompiledProfile | None = None,
        trace=None,
        metrics=None,
        demos_fn: Callable[[], str] | None = None,
        checker: CorrectionChecker | None = None,
        facts_session: str | None = None,
    ):
        self.repo = repo
        self.extractor = extractor
        self.indexer = indexer
        self.session_id = session_id
        self.mode = normalize_extract_mode(mode)
        self.model = model
        self.compiled_profile = compiled_profile
        self.trace = trace
        self.metrics = metrics
        self._demos_fn = demos_fn
        # Lets a corrected fact replace the old one; None keeps both.
        self.checker = checker
        # Where facts are stored: the session itself, or a shared memory.
        self.facts_session = facts_session or session_id
        self.last_miss_flush = False
        # Why the last after_raw or drain did not finish (None = it did).
        self.last_error: Exception | None = None
        if self.metrics is not None:
            self.metrics.set_extract_mode(self.mode)
            self.metrics.observe_extract_queue(
                self.repo.count_pending_extracts(self.session_id)
            )

    def _demos(self) -> str:
        if self._demos_fn is not None:
            return self._demos_fn() or ""
        if self.compiled_profile:
            return str(self.compiled_profile.demonstrations.get("extractor") or "")
        return ""

    def _sync_depth(self):
        if self.metrics is not None:
            self.metrics.observe_extract_queue(
                self.repo.count_pending_extracts(self.session_id)
            )

    def _window(
        self, anchors: list[int] | None
    ) -> tuple[list[StoredMessage], list[StoredMessage]]:
        """``(context, new)`` chat messages for one call.

        ``anchors`` are the user messages of the turns to read; a turn runs up to the next
        user message. Without anchors the newest messages are all new.
        """
        chat = [
            m
            for m in self.repo.list_messages(self.session_id)
            if (m.kind or "chat").strip().lower() == "chat"
        ]
        if anchors is None:
            return [], chat[-EXTRACT_WINDOW:]
        wanted = set(anchors)
        picked: list[int] = []
        inside = False
        for index, msg in enumerate(chat):
            if msg.id in wanted:
                inside = True
            elif msg.role == "user":
                inside = False
            if inside:
                picked.append(index)
        if not picked:
            return [], []
        before = max(EXTRACT_CONTEXT, EXTRACT_WINDOW - len(picked))
        first = picked[0]
        return chat[max(0, first - before) : first], [chat[i] for i in picked]

    def run(
        self, *, deferred: bool = False, anchors: list[int] | None = None
    ) -> tuple[dict, int]:
        """Extract facts from the given turns, or from the newest messages.

        Returns ``(usage, fact_count)``. A fact must cite a new message: earlier ones are
        context, and their facts were stored by their own turn.
        """
        context, new = self._window(anchors)
        if not new:
            return metrics_mod.empty_usage(), 0

        def lines(messages):
            return "\n".join(f"[{m.id}] {m.role}: {m.content[:EXTRACT_CLIP_CHARS]}" for m in messages)

        snippet = lines(new)
        if context:
            snippet = f"(earlier, for context only)\n{lines(context)}\n(new)\n{snippet}"
        new_ids = {m.id for m in new}
        facts, ext_result = self.extractor.extract(
            transcript_snippet=snippet,
            valid_message_ids=new_ids,
            demos=self._demos(),
        )
        usage = metrics_mod.from_llm_result(ext_result)
        if self.trace is not None:
            self.trace.llm(
                model=self.model,
                metrics=usage,
                content=ext_result.get("content") or "",
                name="extract",
                operation="extract",
            )
        written = store_facts(
            self.repo,
            self.indexer,
            self.facts_session,
            facts,
            origin=self.session_id,
            kind="derived",
            checker=self.checker,
            user_text="\n".join(m.content for m in new if m.role == "user"),
        )
        for check in written.checks:
            check_usage = metrics_mod.from_llm_result(check)
            usage = metrics_mod.add_usage(usage, check_usage)
            if self.trace is not None:
                self.trace.llm(
                    model=self.model,
                    metrics=check_usage,
                    content=check.get("content") or "",
                    name="correction",
                    operation="extract",
                )
        if written.error is not None:
            self.last_error = written.error
        n = len(written.texts)
        if self.metrics is not None:
            self.metrics.observe_extract(usage.get("elapsed_ms") or 0.0, facts=n)
        return usage, n

    def enqueue(self, anchor_message_id: int) -> None:
        self.repo.enqueue_extract(self.session_id, anchor_message_id)
        depth = self.repo.count_pending_extracts(self.session_id)
        if self.metrics is not None:
            self.metrics.observe_extract_queue(depth, enqueued=1)

    def keep_for_later(self, anchor_message_id: int) -> None:
        """Queue a turn whose extraction was cut short, unless it already waits."""
        waiting = self.repo.list_pending_extracts(self.session_id)
        if all(job.anchor_message_id != anchor_message_id for job in waiting):
            self.enqueue(anchor_message_id)

    def _run_jobs(self, jobs: list[PendingExtractJob]) -> tuple[dict, bool]:
        """One extraction call for several queued turns. Returns ``(usage, ok)``.

        On failure the jobs stay queued for a later try, up to a limit.
        """
        try:
            usage, _ = self.run(deferred=True, anchors=[j.anchor_message_id for j in jobs])
        except Exception as exc:  # noqa: BLE001 - reported through last_error
            self.last_error = exc
            for job in jobs:
                self.repo.note_extract_error(job.id)
            return metrics_mod.empty_usage(), False
        for job in jobs:
            self.repo.mark_extract_done(job.id)
        return usage, True

    def drain(self, *, reason: str = "lazy") -> dict:
        """Run pending extractions, oldest first. Returns combined usage.

        Neighbouring turns share a call. The first failure ends the drain, since the next
        call would most likely fail too; ``last_error`` then says why.
        """
        self.last_error = None
        combined = metrics_mod.empty_usage()
        before = self.repo.count_pending_extracts(self.session_id)
        jobs = self.repo.list_pending_extracts(self.session_id)
        for start in range(0, len(jobs), EXTRACT_BATCH_TURNS):
            usage, ok = self._run_jobs(jobs[start : start + EXTRACT_BATCH_TURNS])
            combined = metrics_mod.add_usage(combined, usage)
            if not ok:
                break
        depth = self.repo.count_pending_extracts(self.session_id)
        drained = before - depth
        if self.metrics is not None and drained:
            self.metrics.observe_extract_queue(
                depth, drained=drained, reason=reason or "lazy"
            )
        elif self.metrics is not None:
            self._sync_depth()
        return combined

    def pending_count(self) -> int:
        return self.repo.count_pending_extracts(self.session_id)

    def after_raw(self, turn_metrics: dict, *, anchor_message_id: int) -> dict:
        """Post-raw-index hook: enqueue (queue) or run now (waterfall)."""
        self.last_error = None
        if self.mode == "queue":
            self.enqueue(anchor_message_id)
            return turn_metrics
        # Turns whose extraction failed earlier are read along with this one.
        late = self.repo.list_pending_extracts(self.session_id)[: EXTRACT_BATCH_TURNS - 1]
        # Queued before it runs, so a turn interrupted here is read later.
        job = self.repo.enqueue_extract(self.session_id, anchor_message_id)
        usage, _ = self._run_jobs([*late, job])
        self._sync_depth()
        return metrics_mod.add_usage(turn_metrics, usage)

    def note_miss_flush(self) -> None:
        self.last_miss_flush = True
        if self.metrics is not None:
            self.metrics.observe_extract_queue(
                self.pending_count(), miss_flush=True
            )
