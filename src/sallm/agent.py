"""Agent facade — durable session wiring + ask() entrypoint.

Heavy turn logic lives in turn.py. Without state_path, behaves like the
classic in-memory ReAct agent (existing tests keep working).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from . import limits
from . import metrics as metrics_mod
from . import server as server_mod
from .approval import BeforeTool
from .attachments import (
    attachment_row_id,
    content_parts,
    control_attachment_note,
    copy_image,
    memory_attachments,
    parse_image_mentions,
)
from .context import TokenRatio
from .control import (
    INGEST_INSTRUCTION,
    ControlDecision,
    Controller,
    CorrectionChecker,
    MemoryExtractor,
)
from .extract_queue import ExtractScheduler, normalize_extract_mode, should_miss_flush
from .facts import Replaced, replaced_facts, store_facts
from .memory import (
    DefaultQueryComposer,
    HeuristicMemoryGate,
    HyDE,
    LanceVectorStore,
    LiteLLMEmbedder,
    MemoryIndexer,
    PassThroughGate,
    RetrievalConfig,
    TokenChunker,
    resolve_retrieval_config,
    retrieve_hits,
)
from .events import Events, OnEvent
from .limits import StopTurn, TurnLimit, TurnStopped, TurnTimeout
from .llm import complete, usage_hook
from .memories import SESSION_AREAS, MemoryControls
from .memory.index import chunk_id
from .messages import DEFAULT_API_BASE, DEFAULT_MODEL, assistant, system, user
from .models import (
    EmbeddingProfile,
    ModelProfile,
    coerce_think,
    resolve_embedding_profile,
    resolve_model_profile,
)
from .outputs import ToolOutputs
from .prompt import (
    EMPTY_ANSWER_TEXT,
    FAILED_TURN_TEXT,
    STOPPED_TURN_TEXT,
    CompiledProfile,
    Prompt,
    caption_instruction,
    vision_control_rules,
)
from .receipt import MESSAGE_ID_KEY, TURN_QUESTION_KEY, ContextReceipt, hydrate_llm_messages
from .results import RememberResult, SkillFrameRecord, TurnResult
from .retry import is_timeout
from .skills import Skill, SkillRegistry
from .state import SHARED_PREFIX, SessionRepository
from .state.folders import remove_session_folder, session_folder
from .tools import normalize_registry, tool_descriptions
from .turn import TurnRunner, apply_stack_decision

logger = logging.getLogger(__name__)

#: ``remember()`` reads long input in parts of this size, up to a number of parts.
INGEST_PART_CHARS = 8000
INGEST_MAX_PARTS = 8


def _nonempty(value) -> str | None:
    """Return stripped string if non-empty; else None (use built-in baseline)."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _header_map(headers) -> dict[str, str] | None:
    """Copy a header mapping into plain strings, dropping empty values."""
    if not isinstance(headers, dict):
        return None
    cleaned = {}
    for key, value in headers.items():
        name = str(key).strip()
        text = str(value).strip() if value is not None else ""
        if name and text:
            cleaned[name] = text
    return cleaned or None


def _reports_usage(method):
    """Send the model calls made in ``method`` to the agent's ``on_usage``."""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with usage_hook(self.on_usage):
            return method(self, *args, **kwargs)

    return wrapper


class Agent(MemoryControls):
    def __init__(
        self,
        model=None,
        api_base=None,
        api_key=None,
        extra_headers=None,
        think=None,
        tools=None,
        system=None,
        max_steps=5,
        multi_step=True,
        soft_max_steps=None,
        trace=None,
        context=None,
        *,
        session_id: str | None = None,
        state_path: str | Path | None = None,
        vector_path: str | Path | None = None,
        vector_store=None,
        profile: ModelProfile | None = None,
        embedding_profile: EmbeddingProfile | None = None,
        skills: SkillRegistry | None = None,
        compiled_profile: CompiledProfile | None = None,
        retrieval: RetrievalConfig | None = None,
        retrieval_mode: str | None = None,
        search_mode: str | None = None,
        memory_gate: bool | None = None,
        extract_mode: str | None = None,
        embedder=None,
        send_session_id: bool | None = None,
        fit_window: bool | None = None,
        identity: str | None = None,
        tool_output_chars: int | None = None,
        replace_corrected: bool = True,
        always_control: bool = False,
        before_tool: BeforeTool | None = None,
        turn_timeout: float | None = None,
        on_event: OnEvent | None = None,
        on_usage: Callable[[dict], Any] | None = None,
        shared_memory: str | None = None,
        keep_tool_output: bool = True,
    ):
        self.model = model or DEFAULT_MODEL
        self.api_base = api_base or DEFAULT_API_BASE
        key_text = api_key.strip() if isinstance(api_key, str) else ""
        self.api_key = key_text or None
        self.extra_headers = _header_map(extra_headers)
        self.tools = normalize_registry(tools)
        self.max_steps = max_steps
        # Soft limit: once this many tool steps ran, tell the model to wrap up
        # and emit a ``step_limit`` trace event; the turn keeps going until
        # ``max_steps`` (the hard stop). None/0 or >= max_steps disables it.
        self.soft_max_steps = soft_max_steps
        self.multi_step = multi_step
        self.system = system
        # Who the agent is: replaces "You are a helpful assistant." and opens the
        # system prompt. Hosts may reassign it between turns.
        self.identity = identity
        # Host text for the current turn only (see ``ask(turn_notes=...)``).
        self._turn_notes: str | None = None
        # Longest tool output kept, in characters (0 = no limit, ``CliTool.max_output_chars``
        # wins). None = the whole prompt budget: more could never reach the model.
        self.tool_output_chars = tool_output_chars
        # What went wrong this turn without stopping it (``result["warnings"]``).
        self._warnings: list[str] = []
        self._fallbacks: list[str] = []
        # Call the controller on every turn, also when there is nothing for it to decide.
        # Without that, ``goal`` stays empty for an agent with a single skill.
        self.always_control = always_control
        # Asked before every tool call; may allow, refuse or replace it (see sallm.approval).
        self.before_tool = before_tool
        # Seconds a turn may take; ``ask(timeout=...)`` wins. None = no limit.
        self.turn_timeout = turn_timeout
        # Progress of every turn (see sallm.events); ``ask(on_event=...)`` wins.
        self.on_event = on_event
        self.events = Events(None, self._warn)
        # Called once for each model call of this agent, like ``sallm.llm.set_usage_hook``.
        self.on_usage = on_usage
        self._limit: TurnLimit | None = None  # set while a turn runs
        self._closed = False
        self._owns_vector_store = vector_store is None
        self.trace = trace
        self.context = context
        self.profile = profile or resolve_model_profile(
            self.model, api_base=self.api_base
        )
        if api_base:
            self.profile = replace(
                self.profile, api_base=api_base, model=self.model
            )
        self.embedding_profile = embedding_profile or resolve_embedding_profile()
        if self.embedding_profile.api_base == self.profile.api_base:
            # Same server: it wants the same credentials.
            self.embedding_profile = replace(
                self.embedding_profile,
                api_key=self.embedding_profile.api_key or self.api_key,
                extra_headers=self.embedding_profile.extra_headers or self.extra_headers,
            )
        self.skills = skills or SkillRegistry()
        self.compiled_profile = compiled_profile
        if compiled_profile is not None:
            self.profile = compiled_profile.apply_budgets(self.profile)
        if self.api_key:
            self.profile = replace(self.profile, api_key=self.api_key)
        if self.extra_headers:
            self.profile = replace(self.profile, extra_headers=self.extra_headers)
        if think is not None:
            self.profile = replace(self.profile, think=coerce_think(think))
        # A local sallm-server: keep this conversation in its own KV slot and
        # size the budgets to the window it serves. None = only when the
        # server is on this machine or the local network.
        local = server_mod.is_local(self.profile.api_base)
        if send_session_id if send_session_id is not None else local:
            self.profile = replace(self.profile, session_id_header=session_id or "default")
        self._window: int | None = None
        if fit_window if fit_window is not None else local:
            self._window = server_mod.served_window(self.profile.api_base, self.profile.model)
            if self._window:
                self.profile = server_mod.fit_to_window(self.profile, self._window)
        self.token_ratio = TokenRatio(self.profile.chars_per_token)
        self.extract_mode = normalize_extract_mode(extract_mode)

        if retrieval is not None:
            self.retrieval = retrieval
        else:
            self.retrieval = resolve_retrieval_config(
                retrieval_query=retrieval_mode or "instruct",
                search_mode=search_mode or "dense",
                memory_gate=True if memory_gate is None else memory_gate,
            )
        # Legacy alias for banners / older callers.
        self.retrieval_mode = self.retrieval.label

        self.session_id = session_id or "default"
        if self.session_id.startswith(SHARED_PREFIX):
            raise ValueError(f"session ids beginning with {SHARED_PREFIX!r} are reserved")
        # Facts go to, and are found in, a memory that all sessions with this name share.
        self.shared_session: str | None = None
        if shared_memory is not None:
            if not isinstance(shared_memory, str) or not shared_memory.strip():
                raise ValueError("shared_memory is the name of the shared memory, such as a user id")
            if state_path is None:
                raise ValueError("shared_memory needs state_path")
            self.shared_session = SHARED_PREFIX + shared_memory.strip()
        self.last_prompt = None
        self.last_receipt: ContextReceipt | None = None
        self._last_hits: list = []
        self._last_spares: list = []
        self._last_gated = 0
        self._last_miss_flush = False
        self._last_skipped: list[dict] = []
        self._answered = False
        self._question_id: int | None = None
        self._question_text = ""
        self.messages: list[dict] = []

        # Long tool results in full, beside the state file; the model can look things up there.
        self.outputs: ToolOutputs | None = None
        self.repo: SessionRepository | None = None
        self.vector_store = vector_store
        self.embedder = embedder
        self.indexer: MemoryIndexer | None = None
        self.hyde: HyDE | None = None
        self.extracts: ExtractScheduler | None = None
        self.chunker = TokenChunker(
            self.embedding_profile.chunk_tokens,
            self.embedding_profile.chunk_overlap,
        )
        self.composer = DefaultQueryComposer(self.embedding_profile)

        if state_path is not None:
            self.repo = SessionRepository(state_path)
            self.repo.ensure_session(self.session_id, default_skill="converse")
            if keep_tool_output:
                try:
                    folder = session_folder(self.repo.path.parent, "tool_output", self.session_id)
                    self.outputs = ToolOutputs(folder)
                except ValueError as exc:
                    logger.warning("long tool results are not kept: %s", exc)
            if self.shared_session is not None:
                self.repo.ensure_session(self.shared_session, default_skill="converse")
            if self.vector_store is None:
                vpath = vector_path or (Path(state_path).parent / "vectors")
                self.vector_store = LanceVectorStore(
                    vpath, dimensions=self.embedding_profile.dimensions
                )
            if self.embedder is None:
                self.embedder = LiteLLMEmbedder(self.embedding_profile)
            gate = (
                HeuristicMemoryGate()
                if self.retrieval.memory_gate
                else PassThroughGate()
            )
            self.indexer = MemoryIndexer(
                self.repo, self.vector_store, self.embedder, gate=gate
            )
            self._flush_index()
            self.hyde = HyDE(self.profile.helper())
            self._load_transcript()

        ctrl_i = None
        ext_i = None
        ingest_i = None
        if compiled_profile:
            ctrl_i = _nonempty(compiled_profile.instructions.get("controller"))
            ext_i = _nonempty(compiled_profile.instructions.get("extractor"))
            ingest_i = _nonempty(
                compiled_profile.instructions.get("ingest")
            ) or _nonempty(compiled_profile.instructions.get("remember"))
        self.controller = Controller(self.profile.helper(), instruction=ctrl_i)
        self.extractor = MemoryExtractor(self.profile, instruction=ext_i)
        self.ingest_interpreter = MemoryExtractor(
            self.profile, instruction=ingest_i or INGEST_INSTRUCTION
        )
        if self.repo is not None and self.indexer is not None:
            session_metrics = getattr(self.trace, "metrics", None) if self.trace else None
            self.extracts = ExtractScheduler(
                repo=self.repo,
                extractor=self.extractor,
                indexer=self.indexer,
                session_id=self.session_id,
                mode=self.extract_mode,
                model=self.model,
                compiled_profile=self.compiled_profile,
                trace=self.trace,
                metrics=session_metrics,
                facts_session=self.shared_session,
                checker=CorrectionChecker(self.extractor.profile) if replace_corrected else None,
            )
        self.prompt = self._build_prompt()
        self._ensure_system()
        self._turns = TurnRunner(self, view=self._in_memory_view if self.repo is None else None)

    def _build_prompt(self) -> Prompt:
        active = "converse"
        goal = ""
        skill_prompt = ""
        tools = self.tools
        if self.repo is not None:
            active = self.repo.active_skill(self.session_id)
            goal = self.repo.get_goal(self.session_id)
            skill_prompt = self.skills.get(active).prompt
            tools = self.skills.resolve_tools(active, self.tools)
        return Prompt(
            tools_text=tool_descriptions(tools),
            multi_step=self.multi_step,
            extra=self.system,
            skill_prompt=skill_prompt,
            goal=goal,
            compiled=self.compiled_profile,
            think=self.turn_profile.think,
            think_hint=self.profile.think_hint,
            identity=self.identity,
            notes=self._turn_notes,
        )

    def _active(self) -> Skill | None:
        """The skill of this turn; None without durable state."""
        if self.repo is None:
            return None
        name = self.repo.active_skill(self.session_id)
        return self.skills.get(name) if name in self.skills else None

    @property
    def turn_profile(self) -> ModelProfile:
        """``profile`` with the budgets of the active skill, still within the server's window."""
        skill = self._active()
        if skill is None or not skill.budget_overrides:
            return self.profile
        changed = skill.apply_budgets(self.profile)
        return server_mod.fit_to_window(changed, self._window) if self._window else changed

    @property
    def turn_max_steps(self) -> int:
        skill = self._active()
        own = skill.max_steps if skill is not None else None
        return int(self.max_steps if own is None else own)

    def _ensure_system(self):
        self.prompt = self._build_prompt()
        content = self.prompt.system()
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = system(content)
        else:
            self.messages.insert(0, system(content))

    def _load_transcript(self):
        if self.repo is None:
            return
        grouped: dict[int, list[dict]] = {}
        for att in self.repo.list_attachments(self.session_id):
            grouped.setdefault(att.message_id, []).append(att.as_dict())
        loaded = []
        for m in self.repo.list_messages(self.session_id):
            # App-fed ingest stays in SQLite for grounding but must not fill
            # the verbatim recent-history window (see Agent.remember).
            if (m.kind or "chat").strip().lower() == "ingest":
                continue
            if m.role == "assistant":
                loaded.append(assistant(m.content))
            elif m.role == "system":
                loaded.append(system(m.content))
            else:
                msg = user(m.content)
                msg[MESSAGE_ID_KEY] = m.id
                found = grouped.get(m.id)
                if found:
                    msg["attachments"] = found
                loaded.append(msg)
        self.messages = loaded

    def __enter__(self) -> "Agent":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        """Close the state file and the vector index. Call it between turns; twice is fine.

        Nothing is lost: pending fact extractions and unindexed text wait in the state file. A
        ``vector_store`` or ``trace`` passed to the constructor belongs to the host and stays open.
        """
        if self._limit is not None:
            raise RuntimeError("a turn is running; cancel() it and wait before close()")
        if self._closed:
            return
        self._closed = True
        if self.repo is not None:
            self.repo.close()
        if self._owns_vector_store and self.vector_store is not None:
            self.vector_store.close()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this agent is closed")

    def cancel(self) -> bool:
        """Stop the running turn, from another thread. Returns whether a turn was running.

        Running tools are killed and ``ask`` raises :class:`TurnCancelled` at once, also while
        it waits for the model. Ollama models stop writing with it; another server may finish a
        reply that was not streamed. If the answer is already there, ``ask`` returns it and
        leaves the follow-up work for later.
        """
        limit = self._limit
        if limit is None:
            return False
        limit.cancel()
        return True

    def clear(self):
        self._check_open()
        self.messages = []
        self.last_prompt = None
        self.last_receipt = None
        self._last_hits = []
        self._last_spares = []
        self._last_gated = 0
        self._last_miss_flush = False
        if self.repo is not None:
            self.repo.clear_session(self.session_id, default_skill="converse")
            if self.vector_store is not None:
                self.vector_store.delete_session(self.session_id)
            for area in SESSION_AREAS:
                remove_session_folder(self.repo.path.parent, area, self.session_id)
            if self.extracts is not None and self.extracts.metrics is not None:
                self.extracts.metrics.observe_extract_queue(0)
        self._ensure_system()
        ctx = self.context
        if ctx is not None:
            on_clear = getattr(ctx, "on_clear", None)
            if on_clear is not None:
                on_clear()

    @_reports_usage
    def remember(
        self,
        text: str,
        *,
        source: str | None = None,
        index_raw: bool = False,
    ) -> RememberResult:
        """Meaning-first ingest: store source, LLM-interpret, index English facts.

        Does not run ReAct and does not append to the recent-history window.
        Requires a durable session (``state_path``).
        """
        self._check_open()
        if self.repo is None or self.indexer is None:
            raise RuntimeError(
                "remember() requires a durable Agent (pass state_path=...); "
                "legacy in-memory mode has no session memory store."
            )
        body = (text or "").strip()
        if not body:
            raise ValueError("remember() text must be non-empty")

        header = f"[ingest source={source}]\n" if source else "[ingest]\n"
        content = header + body
        stored = self.repo.append_message(
            self.session_id,
            role="user",
            content=content,
            kind="ingest",
        )

        self._warnings = []
        self._fallbacks = []
        self._flush_index()
        raw_chunks = 0
        gated = 0
        if index_raw:
            raw_chunks = len(self._index_text(stored.id, content, kind="ingest"))
            gated = int(self.indexer.last_gated or 0)

        demos = ""
        if self.compiled_profile:
            demos = str(
                self.compiled_profile.demonstrations.get("ingest")
                or self.compiled_profile.demonstrations.get("remember")
                or self.compiled_profile.demonstrations.get("extractor")
                or ""
            )
        # Ingest blocks are denser than turn extracts — allow a longer JSON reply.
        # Prefer headroom even with think disabled (dense 30-line blocks).
        ingest_max = max(int(self.profile.extract_max_tokens), 2048)

        # Long input is read in several calls (cost / quality of one big prompt).
        parts = TokenChunker(INGEST_PART_CHARS // 4, 0).chunk(body)
        skipped_chars = sum(len(p) for p in parts[INGEST_MAX_PARTS:])
        parts = parts[:INGEST_MAX_PARTS]
        if skipped_chars:
            self._warn(
                "ingest",
                f"input too long: the last {skipped_chars} characters were stored but not read",
            )
        usage = metrics_mod.empty_usage()
        fact_texts: list[str] = []
        repeated = 0
        failure: Exception | None = None
        read = 0
        for part in parts:
            snippet = (
                f"Ingest message id: {stored.id}\n"
                f"[{stored.id}] ingest:\n{part}\n"
                f"(Cite source_message_ids: [{stored.id}] only.)"
            )
            try:
                facts, ext_result = self.ingest_interpreter.extract(
                    transcript_snippet=snippet,
                    valid_message_ids={stored.id},
                    demos=demos,
                    max_tokens=ingest_max,
                    auto_ground=True,
                )
            except Exception as exc:  # noqa: BLE001 - raised below if no part worked
                failure = exc
                self._warn("ingest", exc)
                continue
            read += 1
            part_usage = metrics_mod.from_llm_result(ext_result)
            usage = metrics_mod.add_usage(usage, part_usage)
            if self.trace is not None:
                self.trace.llm(
                    model=self.model,
                    metrics=part_usage,
                    content=ext_result.get("content") or "",
                    name="remember",
                    operation="remember",
                )
            written = store_facts(
                self.repo,
                self.indexer,
                self.shared_session or self.session_id,
                facts,
                kind="fact",
                origin=self.session_id,
            )
            if written.error is not None:
                self._warn("indexing", written.error)
            fact_texts.extend(written.texts)
            repeated += written.repeated
        if failure is not None and not read:
            raise failure

        if self.trace is not None and hasattr(self.trace, "remember"):
            self.trace.remember(
                source=source or "",
                chars=len(body),
                facts=len(fact_texts),
                raw_chunks=raw_chunks,
                usage=usage,
            )

        return {
            "message_id": stored.id,
            "facts": len(fact_texts),
            "fact_texts": fact_texts[:20],
            "repeated": repeated,
            "raw_chunks": raw_chunks,
            "gated": gated,
            "parts": len(parts),
            "skipped_chars": skipped_chars,
            "source": source,
            "usage": usage,
            "warnings": list(self._warnings),
        }

    def remember_many(
        self,
        items: list,
        *,
        index_raw: bool = False,
    ) -> list[RememberResult]:
        """Call :meth:`remember` for each string or ``{text, source?}`` dict."""
        results: list[RememberResult] = []
        for item in items or []:
            if isinstance(item, str):
                results.append(self.remember(item, index_raw=index_raw))
            elif isinstance(item, dict):
                results.append(
                    self.remember(
                        str(item.get("text") or ""),
                        source=item.get("source"),
                        index_raw=index_raw,
                    )
                )
            else:
                raise TypeError(
                    f"remember_many items must be str or dict, got {type(item)}"
                )
        return results

    @_reports_usage
    def drain_extracts(self) -> int:
        """Run pending fact extractions now; returns how many jobs were finished.

        With ``extract_mode="queue"`` a host calls this after it delivered the
        answer, so the user never waits for the extraction. A job that fails stays
        pending for a later call, up to a few tries.
        """
        self._check_open()
        if self.extracts is None:
            return 0
        pending = self.extracts.pending_count()
        if not pending:
            return 0
        self.extracts.drain(reason="host")
        if self.extracts.last_error is not None:
            logger.warning(
                "session %s: extraction failed: %s", self.session_id, self.extracts.last_error
            )
        return pending - self.extracts.pending_count()

    def _warn(self, stage: str, problem) -> None:
        """Record something that went wrong but does not stop the turn."""
        if isinstance(problem, BaseException):
            text = " ".join(str(problem).split())[:200]
            detail = f"{type(problem).__name__}: {text}" if text else type(problem).__name__
        else:
            detail = str(problem)
        message = f"{stage}: {detail}"
        if message in self._warnings:
            return
        self._warnings.append(message)
        code = f"{stage}_failed"
        if code not in self._fallbacks:
            self._fallbacks.append(code)
        logger.warning("session %s: %s", self.session_id, message)
        if self.trace is not None and hasattr(self.trace, "warning"):
            self.trace.warning(stage, detail)

    def _flush_index(self) -> None:
        """Index chunks left over from an earlier failure; pause indexing if it fails again."""
        assert self.repo is not None and self.indexer is not None
        self.indexer.paused = False
        try:
            self.indexer.flush_unindexed(self.session_id)
            if self.shared_session is not None:
                # Another agent may have deleted the shared memory meanwhile.
                self.repo.ensure_session(self.shared_session, default_skill="converse")
                self.indexer.flush_unindexed(self.shared_session)
        except Exception as exc:  # noqa: BLE001 - the rows stay for the next try
            self.indexer.paused = True
            self._warn("indexing", exc)

    def _index_text(self, message_id: int, text: str, *, kind: str) -> list:
        """Chunk and index a stored message; on failure the chunks wait in SQLite."""
        assert self.indexer is not None
        try:
            return self.indexer.add_text(
                self.session_id,
                text,
                chunks=self.chunker.chunk(text),
                source_message_id=message_id,
                kind=kind,
            )
        except Exception as exc:  # noqa: BLE001
            self.indexer.paused = True
            self._warn("indexing", exc)
            return []

    @property
    def goal(self) -> str:
        return self.repo.get_goal(self.session_id) if self.repo else ""

    @property
    def stack(self):
        return self.repo.stack(self.session_id) if self.repo else []

    def _prompt_messages(self, messages):
        view = list(messages)
        if self.context is None:
            return view
        return self.context.prepare(view)

    def _in_memory_view(self):
        """Prompt without ``state_path``: the transcript through the context optimizer."""
        messages = hydrate_llm_messages(
            self._prompt_messages(self.messages), prompt=self.prompt, profile=self.profile
        )
        return messages, None

    def _retrieve(self, user_text: str, retrieval_query: str):
        """Vector retrieve; returns (hits, hyde_result_or_None)."""
        if self.vector_store is None or self.embedder is None:
            return [], None
        replaced = self._replaced() if self.repo is not None else None
        result = retrieve_hits(
            store=self.vector_store,
            embedder=self.embedder,
            composer=self.composer,
            session_id=self.session_id,
            user_text=user_text,
            goal=self.repo.get_goal(self.session_id) if self.repo else "",
            config=self.retrieval,
            top_k=self.embedding_profile.top_k,
            retrieval_query=retrieval_query or "",
            hyde=self.hyde if self.retrieval.use_hyde else None,
            min_similarity=self.embedding_profile.min_similarity,
            exclude_ids=replaced.chunk_ids if replaced else frozenset(),
            shared_session=self.shared_session,
        )
        self._last_skipped = list(getattr(result, "skipped", None) or [])
        hits, spares = list(result.hits), list(getattr(result, "spares", None) or [])
        if self.shared_session is not None:
            hits, spares = self._name_sessions(hits), self._name_sessions(spares)
        if replaced and replaced.by_message:
            hits = [self._mark_corrected(hit, replaced.by_message) for hit in hits]
            spares = [self._mark_corrected(hit, replaced.by_message) for hit in spares]
        self._last_spares = spares
        return hits, result.hyde_result

    def _replaced(self) -> Replaced:
        """Corrected facts of this session and of the shared memory."""
        assert self.repo is not None
        found = replaced_facts(self.repo, self.session_id)
        if self.shared_session is None:
            return found
        shared = replaced_facts(self.repo, self.shared_session)
        by_message = {k: list(v) for k, v in found.by_message.items()}
        for message_id, texts in shared.by_message.items():
            by_message.setdefault(message_id, []).extend(texts)
        return Replaced(found.chunk_ids | shared.chunk_ids, by_message)

    def _name_sessions(self, hits: list) -> list:
        """Note on shared facts from which other session they come."""
        if not any(hit.session_id == self.shared_session for hit in hits):
            return hits
        assert self.repo is not None and self.shared_session is not None
        origins = {
            chunk_id(self.shared_session, fact.text): fact.origin
            for fact in self.repo.list_facts(self.shared_session)
        }
        return [
            replace(hit, metadata={**(hit.metadata or {}), "session": origins[hit.id]})
            if origins.get(hit.id, self.session_id) not in (self.session_id, self.shared_session)
            else hit
            for hit in hits
        ]

    @staticmethod
    def _mark_corrected(hit, by_message: dict[int, list[str]]):
        """Note on a passage of the original message that a later fact corrects it."""
        source = hit.source_id or ""
        newer = by_message.get(int(source)) if source.isdigit() else None
        # The correction itself, or a passage that already holds it, needs no note.
        newer = [text for text in newer or [] if text not in hit.text]
        if not newer:
            return hit
        return replace(hit, metadata={**(hit.metadata or {}), "corrected_by": newer[:3]})

    def _search_memory(self, search_text: str, query: str, turn_metrics: dict) -> dict:
        """Retrieve into ``_last_hits``. A failure leaves the turn without memory."""
        self._last_hits = []
        self._last_spares = []
        self._last_skipped = []
        if self.indexer is not None and self.indexer.paused:
            self._warn("retrieval", "skipped, the embedder or vector store is not available")
            return turn_metrics
        try:
            hits, hyde_result = self._retrieve(search_text, query)
        except Exception as exc:  # noqa: BLE001 - answer without memory
            self._warn("retrieval", exc)
            if self.indexer is not None:
                self.indexer.paused = True
            return turn_metrics
        self._last_hits = hits
        if hyde_result is not None:
            hyde_metrics = metrics_mod.from_llm_result(hyde_result)
            turn_metrics = metrics_mod.add_usage(turn_metrics, hyde_metrics)
            if self.trace is not None:
                self.trace.llm(
                    model=self.model,
                    metrics=hyde_metrics,
                    content=hyde_result.get("content") or "",
                    name="hyde",
                    operation="hyde",
                )
        return turn_metrics

    def _store_answer(self, answer: str) -> None:
        """Keep the answer before any follow-up work that could fail."""
        kept, kind = answer, "chat"
        if not (answer or "").strip():
            # With an empty reply in the history, the next turn answers this question instead.
            self._warn("answer", "the model returned an empty reply")
            kept, kind = EMPTY_ANSWER_TEXT, "failed"
        self.messages.append(assistant(kept))
        if self.repo is not None:
            self.repo.append_message(self.session_id, role="assistant", content=kept, kind=kind)
        self._answered = True
        self.events.send("answer", text=answer)

    def _fail_turn(self, exc: BaseException) -> None:
        """Close a turn that raised: the question gets a note instead of an answer.

        What the user said is kept for memory. Only SQLite is used here, since a server is
        probably the reason for the failure.
        """
        if self._answered:
            return
        stopped = isinstance(exc, TurnStopped)
        note = STOPPED_TURN_TEXT if stopped else FAILED_TURN_TEXT
        self.messages.append(assistant(note))
        if self.repo is not None and self._question_id is not None:
            assert self.indexer is not None and self.extracts is not None
            self.repo.append_message(
                self.session_id, role="assistant", content=note, kind="failed"
            )
            self.indexer.paused = True
            self._index_text(self._question_id, self._question_text, kind="raw")
            self.extracts.enqueue(self._question_id)
        if self.trace is not None:
            if hasattr(self.trace, "warning"):
                self.trace.warning("turn", type(exc).__name__)
            self.trace.turn_end(
                answer="",
                metrics=metrics_mod.summarize(metrics_mod.empty_usage()),
                messages=self.messages,
                stopped=("timeout" if isinstance(exc, TurnTimeout) else "cancelled")
                if stopped
                else "error",
            )

    def _finish(self, answer, steps, turn_metrics, stopped=None, *, control_decision=None) -> TurnResult:
        if self.repo is not None:
            prompt_view = self.last_prompt or self._prompt_messages(self.messages)
        else:
            # Metrics compare full transcript vs the optimizer view of that transcript.
            prompt_view = self._prompt_messages(self.messages)
        if self.last_receipt is not None:
            self.last_receipt.fallbacks.extend(
                code for code in self._fallbacks if code not in self.last_receipt.fallbacks
            )
        summary = metrics_mod.summarize(
            turn_metrics,
            context_messages=len(self.messages),
            prompt_messages=len(prompt_view),
        )
        stack_frames: list[SkillFrameRecord] = [
            {"skill": f.skill, "depth": f.depth, "note": f.note}
            for f in self.stack
        ]
        if self.trace is not None:
            self.trace.turn_end(
                answer=answer,
                metrics=summary,
                messages=self.messages,
                stopped=stopped,
                stack=stack_frames,
                goal=self.goal,
                receipt=self.last_receipt,
                control_decision=control_decision,
                gated_chunks=self._last_gated,
                extract_miss_flush=self._last_miss_flush,
            )
        out: TurnResult = {
            "answer": answer,
            "steps": steps,
            "metrics": summary,
            "receipt": self.last_receipt.as_dict() if self.last_receipt else None,
            "goal": self.goal,
            "stack": stack_frames,
            "warnings": list(self._warnings),
        }
        if stopped:
            out["stopped"] = stopped
        return out

    def captioned_digests(self) -> set[str]:
        """SHA-256 digests that already have a caption in this session."""
        if self.repo is None:
            return set()
        return self.repo.captioned_digests(self.session_id)

    def _caption_attachments(
        self,
        attachments: list[dict],
        message_id: int,
        *,
        force_caption: bool = False,
    ):
        """Caption each new image and index the caption as kind=image.

        The same bytes in this session reuse the stored caption unless
        ``force_caption`` is set.
        """
        instruction = caption_instruction(self.compiled_profile)
        total = metrics_mod.empty_usage()
        for att in attachments:
            digest = (att.get("sha256") or "").strip()
            if not force_caption and digest and self.repo is not None:
                prior = self.repo.find_caption_by_sha256(self.session_id, digest)
                if prior:
                    att["caption"] = prior
                    self.repo.set_caption(att["id"], prior)
                    continue
            messages = [
                {"role": "user", "content": content_parts(instruction, [att])}
            ]
            kwargs = self.profile.complete_kwargs(max_tokens=128)
            kwargs["think"] = False
            try:
                result = complete(
                    model=self.model,
                    messages=messages,
                    api_base=self.api_base,
                    **kwargs,
                )
            except Exception as exc:  # noqa: BLE001 - the image is still shown to the model
                self._warn("caption", exc)
                continue
            caption = (result.get("content") or "").strip()
            usage = metrics_mod.from_llm_result(result)
            total = metrics_mod.add_usage(total, usage)
            if self.trace is not None:
                self.trace.llm(
                    model=self.model,
                    metrics=usage,
                    content=caption,
                    name="caption",
                    operation="caption",
                )
            if not caption:
                continue
            att["caption"] = caption
            if self.repo is not None:
                self.repo.set_caption(att["id"], caption)
            if self.indexer is not None:
                try:
                    self.indexer.add_text(
                        self.session_id,
                        caption,
                        chunks=[caption],
                        source_message_id=message_id,
                        kind="image",
                        metadata={
                            "modality": "image",
                            "attachment_id": att["id"],
                            "path": att["path"],
                            "mime": att.get("mime") or "image/png",
                            "filename": att.get("filename") or "",
                        },
                    )
                except Exception as exc:  # noqa: BLE001 - the row waits for flush_unindexed
                    self.indexer.paused = True
                    self._warn("indexing", exc)
        return total

    def ask(
        self,
        user_text: str,
        images=None,
        *,
        force_caption: bool = False,
        pin_skill: str | None = None,
        turn_notes: str | None = None,
        timeout: float | None = None,
        on_event: OnEvent | None = None,
    ) -> TurnResult:
        """Run one turn.

        ``images`` are ``ImageMention`` values supplied by a host (question or
        context). ``@path`` tokens in ``user_text`` are still parsed for the
        CLI. ``force_caption`` recaptions bytes this session has already seen.
        ``pin_skill`` forces this turn onto a registered skill (pushed on the
        stack): the controller still sets the goal and retrieval query, but
        its skill choice is overridden. Unknown names are ignored.
        ``turn_notes`` is host context for this turn only: the model sees it
        next to the question, but it is not stored as the user's words, so it
        never reaches the history, the vector index or fact extraction.

        ``result["warnings"]`` lists parts that failed without stopping the turn (retrieval,
        indexing, fact extraction ...). If the turn itself fails, the exception is raised and
        the question stays in the session with a note instead of an answer.

        ``timeout`` ends the turn after that many seconds with :class:`TurnTimeout`; time spent
        in ``before_tool`` does not count. :meth:`cancel` ends it with :class:`TurnCancelled`.
        ``on_event`` gets the progress of the turn, the answer text as it is written included
        (see :mod:`sallm.events`).
        """
        self._check_open()
        if self._limit is not None:
            raise RuntimeError("this agent is already running a turn")
        limit = TurnLimit(timeout if timeout is not None else self.turn_timeout)
        self._turn_notes = (turn_notes or "").strip() or None
        self._warnings = []
        self._fallbacks = []
        self._answered = False
        self._question_id = None
        self._question_text = ""
        text, mentions = parse_image_mentions(user_text)
        if images:
            mentions = [*mentions, *list(images)]
        started = len(self.messages)
        self.events = Events(on_event or self.on_event, self._warn)
        self._limit = limit
        try:
            with limits.active(limit), usage_hook(self.on_usage):
                if self.repo is None:
                    return self._ask_in_memory(text, memory_attachments(mentions))
                return self._ask_durable(
                    text, mentions, force_caption=force_caption, pin_skill=pin_skill
                )
        except StopTurn as stop:
            self._close_failed_turn(stop.error, started)
            raise stop.error from stop.__context__
        except BaseException as exc:
            self._close_failed_turn(exc, started)
            raise
        finally:
            self._limit = None

    def _close_failed_turn(self, exc: BaseException, started: int) -> None:
        if len(self.messages) <= started:
            return
        try:
            self._fail_turn(exc)
        except Exception:  # noqa: BLE001 - never hide the original error
            logger.exception("session %s: could not close a failed turn", self.session_id)

    def _ask_in_memory(self, text: str, attachments: list[dict]):
        """One turn without ``state_path``: full transcript, no memory, no skills."""
        self._ensure_system()
        message = user(text)
        if attachments:
            message["attachments"] = attachments
        self.messages.append(message)
        if self.trace is not None:
            self.trace.turn_start(text, self.messages, model=self.model)
        answer, steps, turn_metrics, stopped = self._turns.run_react(
            None, self.tools, metrics_mod.empty_usage()
        )
        self._store_answer(answer)
        return self._finish(answer, steps, turn_metrics, stopped=stopped)

    def _ask_durable(self, text: str, mentions, *, force_caption: bool, pin_skill: str | None):
        assert self.repo is not None and self.indexer is not None
        turn_metrics = metrics_mod.empty_usage()
        steps = []
        self._last_miss_flush = False
        if self.trace is not None:
            self.trace.turn_start(text, self.messages, model=self.model)

        stored = self.repo.append_message(
            self.session_id, role="user", content=text, kind="chat"
        )
        self._question_id, self._question_text = stored.id, text
        message = user(text)
        # Marks where this turn starts: compile_prompt_messages puts the
        # per-turn context (memory, goal) just before it. Never sent to the LLM.
        message[TURN_QUESTION_KEY] = True
        message[MESSAGE_ID_KEY] = stored.id
        self.messages.append(message)
        self._flush_index()
        attachments = []
        for mention in mentions:
            dest, digest, mime = copy_image(
                self.repo.path.parent, self.session_id, mention
            )
            row = self.repo.add_attachment(
                self.session_id,
                attachment_id=attachment_row_id(
                    self.session_id, stored.id, mention.role, digest
                ),
                message_id=stored.id,
                role=mention.role,
                mime=mime,
                sha256=digest,
                filename=mention.filename,
                path=str(dest),
            )
            attachments.append(row.as_dict())
        if attachments:
            message["attachments"] = attachments
            caption_usage = self._caption_attachments(
                attachments, stored.id, force_caption=force_caption
            )
            turn_metrics = metrics_mod.add_usage(turn_metrics, caption_usage)

        demos = ""
        if self.compiled_profile:
            demos = str(
                self.compiled_profile.demonstrations.get("controller") or ""
            )
        note = ""
        if attachments:
            note = control_attachment_note(
                attachments, rules=vision_control_rules(self.compiled_profile)
            )
        goal = self.repo.get_goal(self.session_id)
        active_skill = self.repo.active_skill(self.session_id)
        choices = self.skills.selectable()
        needed = (
            self.always_control
            or self.retrieval.use_rewrite
            or bool(pin_skill)
            or any(name != active_skill for name in choices)
        )
        ctrl_result: dict | None = None
        if not needed:
            # One skill and no query rewriting: nothing to decide, so no model call.
            if goal:
                self.repo.set_goal(self.session_id, "")
            decision = ControlDecision("", "keep", active_skill, text.strip()[:200])
        else:
            self.events.send("status", stage="control")
            try:
                decision, ctrl_result = self.controller.decide(
                    user_text=text,
                    goal=goal,
                    active_skill=active_skill,
                    skill_descriptions=self.skills.descriptions(),
                    demos=demos,
                    attachment_note=note,
                )
            except Exception as exc:
                if is_timeout(exc):
                    raise  # the answer would wait for the same stalled server
                self._warn("control", exc)
                decision = self.controller.fallback(
                    user_text=text, goal=goal, active_skill=active_skill
                )
        if ctrl_result is not None:
            ctrl_metrics = metrics_mod.from_llm_result(ctrl_result)
            turn_metrics = metrics_mod.add_usage(turn_metrics, ctrl_metrics)
            if self.trace is not None:
                self.trace.llm(
                    model=self.model,
                    metrics=ctrl_metrics,
                    content=ctrl_result.get("content") or "",
                    name="control",
                    operation="control",
                )
        if pin_skill and pin_skill in set(self.skills.names()):
            decision = replace(decision, skill=pin_skill, action="push")
        elif decision.skill not in set(self.skills.names()):
            decision = replace(
                decision,
                skill=self.repo.active_skill(self.session_id),
                fallback=True,
            )
        active = apply_stack_decision(
            self.repo, self.session_id, decision, self.skills
        )
        if self.trace is not None:
            self.trace.control(decision)
        self._ensure_system()

        rq = decision.retrieval_query or ""
        self.events.send("status", stage="memory")
        search_text = text
        captions = [
            (item.get("caption") or "").strip()
            for item in attachments
            if (item.get("caption") or "").strip()
        ]
        if captions:
            search_text = text + "\n" + "\n".join(captions)
        turn_metrics = self._search_memory(search_text, rq, turn_metrics)

        # Queue mode: drain pending extracts after retrieve.
        # Miss (query + zero hits + pending) → drain + one re-retrieve.
        # Otherwise drain lazily so backlog still clears without a miss.
        if self.extracts is not None and self.extract_mode == "queue":
            pending = self.extracts.pending_count()
            miss = should_miss_flush(rq, self._last_hits, pending)
            if pending > 0:
                if miss:
                    self.extracts.note_miss_flush()
                    self._last_miss_flush = True
                drained = self.extracts.drain(reason="miss" if miss else "lazy")
                turn_metrics = metrics_mod.add_usage(turn_metrics, drained)
                self._warn_extract()
            if miss and not self.indexer.paused:
                turn_metrics = self._search_memory(search_text, rq, turn_metrics)

        self.token_ratio.settle()
        tools = self.skills.resolve_tools(active, self.tools)
        answer, react_steps, turn_metrics, stopped = self._turns.run_react(
            None, tools, turn_metrics
        )
        steps.extend(react_steps)
        self._store_answer(answer)

        # The answer is safe. Whatever fails from here on is a warning.
        self._last_gated = 0
        self.events.send("status", stage="facts")
        try:
            self._index_text(stored.id, text, kind="raw")
            self._last_gated = int(self.indexer.last_gated or 0)
            if self.extracts is not None:
                turn_metrics = self.extracts.after_raw(
                    turn_metrics, anchor_message_id=stored.id
                )
                self._warn_extract()
        except StopTurn as stop:
            # Unindexed text is already kept for the next turn; the extraction may not be.
            if self.extracts is not None:
                self.extracts.keep_for_later(stored.id)
            self._warn("memory", f"left for a later turn, {stop.error}")

        return self._finish(
            answer, steps, turn_metrics, stopped=stopped, control_decision=decision
        )

    def _warn_extract(self) -> None:
        if self.extracts is not None and self.extracts.last_error is not None:
            self._warn("extraction", self.extracts.last_error)
