"""Agent facade — durable session wiring + ask() entrypoint.

Heavy turn logic lives in turn.py. Without state_path, behaves like the
classic in-memory ReAct agent (existing tests keep working).
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

from . import metrics as metrics_mod
from . import server as server_mod
from .attachments import (
    attachment_row_id,
    content_parts,
    control_attachment_note,
    copy_image,
    memory_attachments,
    parse_image_mentions,
)
from .control import Controller, MemoryExtractor, INGEST_INSTRUCTION
from .extract_queue import ExtractScheduler, normalize_extract_mode, should_miss_flush
from .legacy_ask import ask_legacy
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
from .llm import complete
from .messages import DEFAULT_API_BASE, DEFAULT_MODEL, assistant, system, user
from .models import (
    EmbeddingProfile,
    ModelProfile,
    coerce_think,
    resolve_embedding_profile,
    resolve_model_profile,
)
from .prompt import CompiledProfile, Prompt, caption_instruction, vision_control_rules
from .receipt import TURN_QUESTION_KEY, ContextReceipt
from .skills import SkillRegistry
from .state import SessionRepository
from .tools import normalize_registry, tool_descriptions
from .turn import TurnRunner, apply_stack_decision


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


class Agent:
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
        if fit_window if fit_window is not None else local:
            window = server_mod.served_window(self.profile.api_base, self.profile.model)
            if window:
                self.profile = server_mod.fit_to_window(self.profile, window)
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
        self.last_prompt = None
        self.last_receipt: ContextReceipt | None = None
        self._last_hits = []
        self._last_gated = 0
        self._last_miss_flush = False
        self.messages = []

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
            self.indexer.flush_unindexed(self.session_id)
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
            )
        self.prompt = self._build_prompt()
        self._ensure_system()
        self._turns = TurnRunner(self)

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
            think=self.profile.think,
            think_hint=self.profile.think_hint,
        )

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
                found = grouped.get(m.id)
                if found:
                    msg["attachments"] = found
                loaded.append(msg)
        self.messages = loaded

    def clear(self):
        self.messages = []
        self.last_prompt = None
        self.last_receipt = None
        self._last_hits = []
        self._last_gated = 0
        self._last_miss_flush = False
        if self.repo is not None:
            self.repo.clear_session(self.session_id, default_skill="converse")
            if self.vector_store is not None:
                self.vector_store.delete_session(self.session_id)
            media = self.repo.path.parent / "media" / self.session_id
            if media.is_dir():
                shutil.rmtree(media, ignore_errors=True)
            if self.extracts is not None and self.extracts.metrics is not None:
                self.extracts.metrics.observe_extract_queue(0)
        self._ensure_system()
        ctx = self.context
        if ctx is not None:
            on_clear = getattr(ctx, "on_clear", None)
            if on_clear is not None:
                on_clear()

    def remember(
        self,
        text: str,
        *,
        source: str | None = None,
        index_raw: bool = False,
    ) -> dict:
        """Meaning-first ingest: store source, LLM-interpret, index English facts.

        Does not run ReAct and does not append to the recent-history window.
        Requires a durable session (``state_path``).
        """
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

        raw_chunks = 0
        gated = 0
        if index_raw:
            stored_chunks = self.indexer.add_text(
                self.session_id,
                content,
                chunks=self.chunker.chunk(content),
                source_message_id=stored.id,
                kind="ingest",
            )
            raw_chunks = len(stored_chunks)
            gated = int(self.indexer.last_gated or 0)

        # Cap what we send to the interpreter (cost / quality).
        snippet_body = body if len(body) <= 8000 else body[:8000] + "\n… [truncated]"
        snippet = (
            f"Ingest message id: {stored.id}\n"
            f"[{stored.id}] ingest:\n{snippet_body}\n"
            f"(Cite source_message_ids: [{stored.id}] only.)"
        )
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
        facts, ext_result = self.ingest_interpreter.extract(
            transcript_snippet=snippet,
            valid_message_ids={stored.id},
            demos=demos,
            max_tokens=ingest_max,
            auto_ground=True,
        )
        usage = metrics_mod.from_llm_result(ext_result)
        if self.trace is not None:
            self.trace.llm(
                model=self.model,
                metrics=usage,
                content=ext_result.get("content") or "",
                name="remember",
                operation="remember",
            )

        fact_texts: list[str] = []
        for fact in facts:
            self.repo.add_derived(
                self.session_id, fact.text, fact.source_message_ids
            )
            self.indexer.add_text(
                self.session_id,
                fact.text,
                chunks=[fact.text],
                source_message_id=fact.source_message_ids[0],
                kind="fact",
            )
            fact_texts.append(fact.text)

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
            "raw_chunks": raw_chunks,
            "gated": gated,
            "source": source,
            "usage": usage,
        }

    def remember_many(
        self,
        items: list,
        *,
        index_raw: bool = False,
    ) -> list[dict]:
        """Call :meth:`remember` for each string or ``{text, source?}`` dict."""
        results: list[dict] = []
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

    def _retrieve(self, user_text: str, retrieval_query: str):
        """Vector retrieve; returns (hits, hyde_result_or_None)."""
        if self.vector_store is None or self.embedder is None:
            return [], None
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
        )
        return result.hits, result.hyde_result

    def _finish(self, answer, steps, turn_metrics, stopped=None, *, control_decision=None):
        self.messages.append(assistant(answer))
        if self.repo is not None:
            self.repo.append_message(
                self.session_id, role="assistant", content=answer, kind="chat"
            )
        prompt_view = self.last_prompt or self._prompt_messages(self.messages)
        summary = metrics_mod.summarize(
            turn_metrics,
            context_messages=len(self.messages),
            prompt_messages=len(prompt_view),
        )
        stack_frames = [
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
        out = {
            "answer": answer,
            "steps": steps,
            "metrics": summary,
            "receipt": self.last_receipt.as_dict() if self.last_receipt else None,
            "goal": self.goal,
            "stack": stack_frames,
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
            except Exception:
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
        return total

    def ask(
        self,
        user_text: str,
        images=None,
        *,
        force_caption: bool = False,
        pin_skill: str | None = None,
    ):
        """Run one turn.

        ``images`` are ``ImageMention`` values supplied by a host (question or
        context). ``@path`` tokens in ``user_text`` are still parsed for the
        CLI. ``force_caption`` recaptions bytes this session has already seen.
        ``pin_skill`` forces this turn onto a registered skill (pushed on the
        stack): the controller still sets the goal and retrieval query, but
        its skill choice is overridden. Unknown names are ignored.
        """
        text, mentions = parse_image_mentions(user_text)
        if images:
            mentions = [*mentions, *list(images)]
        if self.repo is None:
            return ask_legacy(self, text, memory_attachments(mentions))

        turn_metrics = metrics_mod.empty_usage()
        steps = []
        self._last_miss_flush = False
        if self.trace is not None:
            self.trace.turn_start(text, self.messages, model=self.model)

        stored = self.repo.append_message(
            self.session_id, role="user", content=text, kind="chat"
        )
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
        message = user(text)
        # Marks where this turn starts: compile_prompt_messages puts the
        # per-turn context (memory, goal) just before it. Never sent to the LLM.
        message[TURN_QUESTION_KEY] = True
        if attachments:
            message["attachments"] = attachments
        self.messages.append(message)
        if attachments:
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
        decision, ctrl_result = self.controller.decide(
            user_text=text,
            goal=self.repo.get_goal(self.session_id),
            active_skill=self.repo.active_skill(self.session_id),
            skill_descriptions=self.skills.descriptions(),
            demos=demos,
            attachment_note=note,
        )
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

        self._last_hits = []
        rq = decision.retrieval_query or ""
        search_text = text
        captions = [
            (item.get("caption") or "").strip()
            for item in attachments
            if (item.get("caption") or "").strip()
        ]
        if captions:
            search_text = text + "\n" + "\n".join(captions)
        try:
            hits, hyde_result = self._retrieve(search_text, rq)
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
        except Exception:
            self._last_hits = []

        # Queue mode: drain pending extracts after retrieve.
        # Miss (query + zero hits + pending) → drain + one re-retrieve.
        # Otherwise drain lazily so backlog still clears without a miss.
        if self.extracts is not None and self.extract_mode == "queue":
            pending = self.extracts.pending_count()
            if should_miss_flush(rq, self._last_hits, pending):
                self.extracts.note_miss_flush()
                self._last_miss_flush = True
                drained = self.extracts.drain(reason="miss")
                turn_metrics = metrics_mod.add_usage(turn_metrics, drained)
                try:
                    hits, _ = self._retrieve(search_text, rq)
                    self._last_hits = hits
                except Exception:
                    pass
            elif pending > 0:
                drained = self.extracts.drain(reason="lazy")
                turn_metrics = metrics_mod.add_usage(turn_metrics, drained)

        tools = self.skills.resolve_tools(active, self.tools)
        answer, react_steps, turn_metrics, stopped = self._turns.run_react(
            None, tools, turn_metrics
        )
        steps.extend(react_steps)

        self._last_gated = 0
        if self.indexer is not None:
            self.indexer.add_text(
                self.session_id,
                text,
                chunks=self.chunker.chunk(text),
                source_message_id=stored.id,
                kind="raw",
            )
            self._last_gated = int(self.indexer.last_gated or 0)
            if self.extracts is not None:
                turn_metrics = self.extracts.after_raw(
                    turn_metrics, anchor_message_id=stored.id
                )

        return self._finish(
            answer, steps, turn_metrics, stopped=stopped, control_decision=decision
        )
