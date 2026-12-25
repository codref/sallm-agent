"""Optional OpenTelemetry-shaped tracing — plain dicts, zero deps, no SDK.

When Agent.trace is None the agent never calls into this module.
Events follow GenAI-ish attribute names so JSONL and OTLP stay aligned.

Correlation: one session.id per Tracer, one trace_id per ask() turn,
one root `ask` span closed at turn end (children nest under it).
"""

from __future__ import annotations

import atexit
import json
import queue
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from importlib import metadata
from pathlib import Path

DEFAULT_TRUNCATE = 512


def _trace_id():
    return secrets.token_hex(16)


def _span_id():
    return secrets.token_hex(8)


def _session_id():
    return secrets.token_hex(8)


def _now_ns():
    return time.time_ns()


def truncate(text, limit=DEFAULT_TRUNCATE):
    """Truncate one content field; limit<=0 means no truncation.

    Callers must truncate each message/field separately — never the joined prompt.
    """
    if text is None:
        return ""
    text = str(text)
    if limit is None or limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + f"…(+{len(text) - limit})"


def multi_sink(*sinks):
    """Fan-out to several emit callables."""

    def emit(event):
        for sink in sinks:
            sink(event)

    return emit


def jsonl_sink(path):
    """Append one JSON object per line to path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def emit(event):
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    return emit


def _attr_value(v):
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int) and not isinstance(v, bool):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, (list, dict)):
        return {"stringValue": json.dumps(v, ensure_ascii=False, default=str)}
    return {"stringValue": str(v)}


def _otlp_attributes(attrs):
    return [{"key": k, "value": _attr_value(v)} for k, v in (attrs or {}).items()]


def _package_version() -> str:
    try:
        return metadata.version("sallm-agent")
    except metadata.PackageNotFoundError:
        return "unknown"


# OTLP span status codes.
_STATUS_OK = 1
_STATUS_ERROR = 2

# Spans waiting to be sent; more than this are dropped rather than slowing the agent.
OTLP_QUEUE_SIZE = 2048
# Longest wait for unsent spans when the process ends.
OTLP_EXIT_WAIT = 5.0


class OtlpHttpSink:
    """Callable sink: each event becomes one OTLP/HTTP JSON span, sent from its own thread.

    Emitting only queues the event, so a slow or missing collector never delays a turn.
    Failures are reported once on stderr. ``flush()`` waits for what is queued.
    """

    def __init__(self, endpoint: str, service_name: str = "sallm", *, timeout: float = 2.0):
        endpoint = endpoint.rstrip("/")
        if not endpoint.endswith("/v1/traces"):
            endpoint = endpoint + "/v1/traces"
        self.endpoint = endpoint
        self.service_name = service_name
        self.timeout = timeout
        self._version = _package_version()
        self._queue: queue.Queue = queue.Queue(maxsize=OTLP_QUEUE_SIZE)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._warned = False

    def __call__(self, event: dict) -> None:
        if event.get("otlp") is False:
            return
        # Tempo rejects null/empty traceId and empty parentSpanId.
        if not event.get("trace_id") or not event.get("span_id"):
            self._warn("otlp emit skipped: missing traceId/spanId")
            return
        self._start()
        try:
            self._queue.put_nowait(self._body(event))
        except queue.Full:
            self._warn("otlp queue is full: spans are being dropped")

    def flush(self, timeout: float = OTLP_EXIT_WAIT) -> bool:
        """Wait until everything queued was sent (or failed). False when time ran out."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
        return True

    def _start(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                if self._thread is None:
                    atexit.register(self.flush)
                self._thread = threading.Thread(
                    target=self._run, name="sallm-otlp", daemon=True
                )
                self._thread.start()

    def _run(self) -> None:
        while True:
            body = self._queue.get()
            try:
                self._send(body)
            except Exception as exc:  # noqa: BLE001 - tracing never breaks the host
                self._warn(f"otlp emit failed: {exc}")
            finally:
                self._queue.task_done()

    def _warn(self, message: str) -> None:
        if not self._warned:
            self._warned = True
            print(f"[sallm trace] {message}", file=sys.stderr)

    def _body(self, event: dict) -> bytes:
        start_ns = event.get("start_ns") or event.get("ts_ns") or _now_ns()
        end_ns = event.get("end_ns") or start_ns
        attrs = dict(event.get("attrs") or {})
        resource_attrs = [
            {"key": "service.name", "value": {"stringValue": self.service_name}},
        ]
        # Mirror session onto the resource so Tempo/Grafana tag search finds it.
        sid = attrs.get("session.id")
        if sid:
            resource_attrs.append(
                {"key": "session.id", "value": {"stringValue": str(sid)}}
            )
        error = event.get("status") == "error"
        span = {
            "traceId": event["trace_id"],
            "spanId": event["span_id"],
            "name": event.get("name") or event.get("kind") or "event",
            "kind": 1,  # INTERNAL
            "startTimeUnixNano": str(start_ns),
            "endTimeUnixNano": str(end_ns),
            "attributes": _otlp_attributes(attrs),
            "status": {"code": _STATUS_ERROR if error else _STATUS_OK},
        }
        parent = event.get("parent_id") or ""
        if parent:
            span["parentSpanId"] = parent
        body = {
            "resourceSpans": [
                {
                    "resource": {"attributes": resource_attrs},
                    "scopeSpans": [
                        {
                            "scope": {"name": "sallm", "version": self._version},
                            "spans": [span],
                        }
                    ],
                }
            ]
        }
        return json.dumps(body).encode("utf-8")

    def _send(self, body: bytes) -> None:
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            detail = (exc.read() or b"")[:200].decode("utf-8", "replace")
            self._warn(f"otlp emit failed: {exc}" + (f" — {detail}" if detail else ""))


def otlp_http_sink(endpoint, service_name="sallm") -> OtlpHttpSink:
    """Sink that POSTs each event as one OTLP/HTTP JSON span, in the background."""
    return OtlpHttpSink(endpoint, service_name)


class Tracer:
    """Owns session + turn ids; emit is any callable(event_dict).

    debug: store prompt / context / completion text on spans (truncated).
    truncate: max chars per content field (each message, completion, etc.);
    <=0 means unlimited. Joined views are built from already-truncated fields
    and are not truncated again as one blob.
    """

    def __init__(
        self,
        emit,
        debug=False,
        truncate=DEFAULT_TRUNCATE,
        session_id=None,
        include_messages=None,
        metrics=None,
    ):
        self.emit = emit
        self.debug = bool(debug)
        # Back-compat: include_messages=True implies debug.
        if include_messages is not None:
            self.debug = self.debug or bool(include_messages)
        self.truncate = DEFAULT_TRUNCATE if truncate is None else int(truncate)
        self.session_id = session_id or _session_id()
        self.metrics = metrics  # SessionMetrics | None
        self.turn_index = 0
        self.trace_id = None
        self.turn_span_id = None
        self._turn_start_ns = None
        self._llm_span_id = None

    def _ensure_trace_id(self):
        """Allocate a root trace when emitting outside ask() (e.g. remember)."""
        if not self.trace_id:
            self.trace_id = _trace_id()

    def _t(self, text):
        """Truncate a single content field (not a joined multi-message string)."""
        return truncate(text, self.truncate)

    def _base_attrs(self):
        return {
            "session.id": self.session_id,
            "gen_ai.conversation.id": self.session_id,
            "turn.index": self.turn_index,
        }

    def _event(
        self,
        kind,
        attrs,
        parent_id=None,
        span_id=None,
        start_ns=None,
        end_ns=None,
        name=None,
        otlp=True,
        error=False,
    ):
        now = _now_ns()
        start_ns = start_ns if start_ns is not None else now
        end_ns = end_ns if end_ns is not None else now
        merged = {**self._base_attrs(), **(attrs or {})}
        event = {
            "ts": time.time(),
            "ts_ns": now,
            "start_ns": start_ns,
            "end_ns": end_ns,
            "trace_id": self.trace_id,
            "span_id": span_id or _span_id(),
            "parent_id": parent_id,
            "kind": kind,
            "name": name or kind,
            "attrs": merged,
            "status": "error" if error else "ok",
            "otlp": otlp,
        }
        self.emit(event)
        return event

    def _context_attrs(self, messages, *, full=False):
        msgs = messages or []
        attrs = {"context.messages": len(msgs)}
        snapshot = []
        for m in msgs:
            role = m.get("role") or "?"
            content = m.get("content") or ""
            entry = {"role": role, "chars": len(content)}
            if full or self.debug:
                # Per-message truncate (limit applies to each content, not the list).
                entry["content"] = self._t(content)
            snapshot.append(entry)
        attrs["context.snapshot"] = snapshot
        if self.debug:
            # Join already-truncated fields; do not truncate the joined string.
            lines = []
            for m in msgs:
                role = m.get("role") or "?"
                content = self._t(m.get("content") or "")
                lines.append(f"{role}: {content}")
            attrs["gen_ai.input.messages"] = "\n---\n".join(lines)
        return attrs

    def turn_start(self, user_text, messages, model=None):
        self.turn_index += 1
        self.trace_id = _trace_id()
        self.turn_span_id = _span_id()
        self._turn_start_ns = _now_ns()
        self._llm_span_id = None
        attrs = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.request.model": model or "",
            "user.text.chars": len(user_text or ""),
            **self._context_attrs(messages),
        }
        if self.debug:
            attrs["user.text"] = self._t(user_text or "")
        # JSONL marker only — OTLP gets one closed `ask` span at turn_end.
        self._event(
            "turn.start",
            attrs,
            parent_id=None,
            span_id=self.turn_span_id,
            name="ask",
            start_ns=self._turn_start_ns,
            otlp=False,
        )

    def llm(
        self,
        model,
        metrics,
        content=None,
        reasoning=None,
        messages=None,
        *,
        name="chat",
        operation="chat",
    ):
        metrics = metrics or {}
        content = content or ""
        reasoning = reasoning or ""
        self._ensure_trace_id()
        end_ns = _now_ns()
        start_ns = end_ns - int((metrics.get("elapsed_ms") or 0) * 1_000_000)
        span_name = name or "chat"
        rtok = int(metrics.get("reasoning_tokens") or 0)
        rch = len(reasoning) if reasoning else int(metrics.get("reasoning_chars") or 0)
        attrs = {
            "gen_ai.operation.name": operation or "chat",
            "gen_ai.request.model": model or "",
            "gen_ai.usage.input_tokens": metrics.get("prompt_tokens", 0),
            "gen_ai.usage.output_tokens": metrics.get("completion_tokens", 0),
            "gen_ai.usage.total_tokens": metrics.get("total_tokens", 0),
            "gen_ai.usage.reasoning_tokens": rtok,
            "elapsed_ms": metrics.get("elapsed_ms", 0.0),
            "content.chars": len(content),
            "reasoning.chars": rch,
        }
        if self.debug:
            if messages is not None:
                attrs.update(self._context_attrs(messages, full=True))
            attrs["gen_ai.completion"] = self._t(content)
            if reasoning:
                attrs["gen_ai.reasoning"] = self._t(reasoning)
        span_id = _span_id()
        self._llm_span_id = span_id
        self._event(
            "llm",
            attrs,
            parent_id=self.turn_span_id,
            span_id=span_id,
            name=span_name,
            start_ns=start_ns,
            end_ns=end_ns,
        )
        if self.metrics is not None:
            self.metrics.observe_llm(
                model=model,
                prompt_tokens=metrics.get("prompt_tokens", 0),
                completion_tokens=metrics.get("completion_tokens", 0),
                total_tokens=metrics.get("total_tokens", 0),
                elapsed_ms=metrics.get("elapsed_ms", 0.0),
                reasoning_tokens=rtok,
                reasoning_chars=rch,
            )
        return span_id

    def remember(
        self,
        *,
        source: str = "",
        chars: int = 0,
        facts: int = 0,
        raw_chunks: int = 0,
        usage=None,
    ):
        """JSONL/OTLP marker for Agent.remember (meaning-first ingest)."""
        usage = usage or {}
        # Standalone root span — not nested under ask().
        self._ensure_trace_id()
        end_ns = _now_ns()
        start_ns = end_ns - int((usage.get("elapsed_ms") or 0) * 1_000_000)
        root_id = _span_id()
        attrs = {
            "gen_ai.operation.name": "remember",
            "sallm.remember.source": source or "",
            "sallm.remember.chars": int(chars or 0),
            "sallm.remember.facts": int(facts or 0),
            "sallm.remember.raw_chunks": int(raw_chunks or 0),
            "gen_ai.usage.input_tokens": usage.get("prompt_tokens", 0),
            "gen_ai.usage.output_tokens": usage.get("completion_tokens", 0),
            "gen_ai.usage.total_tokens": usage.get("total_tokens", 0)
            or (
                int(usage.get("prompt_tokens") or 0)
                + int(usage.get("completion_tokens") or 0)
            ),
            "elapsed_ms": usage.get("elapsed_ms", 0.0),
        }
        self._event(
            "remember",
            attrs,
            parent_id=None,
            span_id=root_id,
            name="remember",
            start_ns=start_ns,
            end_ns=end_ns,
        )
        if self.metrics is not None:
            self.metrics.observe_remember(
                chars=chars,
                facts=facts,
                raw_chunks=raw_chunks,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                elapsed_ms=usage.get("elapsed_ms", 0.0),
            )

    def tool(
        self,
        name,
        command,
        observation=None,
        stdout=None,
        stderr=None,
        returncode=None,
        intermediate=False,
        elapsed_ms=None,
        parent_id=None,
    ):
        end_ns = _now_ns()
        if elapsed_ms is not None:
            start_ns = end_ns - int(elapsed_ms * 1_000_000)
        else:
            start_ns = end_ns
        attrs = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name or "",
            "tool.command": list(command or []),
            "tool.returncode": returncode if returncode is not None else 0,
            "tool.intermediate": bool(intermediate),
        }
        if elapsed_ms is not None:
            attrs["elapsed_ms"] = elapsed_ms
        if observation is not None:
            attrs["tool.observation"] = self._t(observation)
        if self.debug:
            if stdout is not None:
                attrs["tool.stdout"] = self._t(stdout)
            if stderr is not None:
                attrs["tool.stderr"] = self._t(stderr)
        span_name = f"tool {name}" if name else "tool"
        self._event(
            "tool",
            attrs,
            parent_id=parent_id or self._llm_span_id or self.turn_span_id,
            name=span_name,
            start_ns=start_ns,
            end_ns=end_ns,
            error=bool(returncode),
        )
        if self.metrics is not None:
            self.metrics.observe_tool(
                name=name,
                elapsed_ms=elapsed_ms or 0.0,
                returncode=returncode if returncode is not None else 0,
            )

    def nudge(self, text):
        attrs = {"nudge.text.chars": len(text or "")}
        if self.debug:
            attrs["nudge.text"] = self._t(text or "")
        self._event(
            "nudge",
            attrs,
            parent_id=self.turn_span_id,
            name="nudge",
        )

    def step_limit(self, which, steps, limit):
        """Soft limit reached (turn continues) or hard limit (tools stop)."""
        self._event(
            "step_limit",
            {
                "sallm.step_limit.kind": which,
                "sallm.step_limit.steps": int(steps),
                "sallm.step_limit.limit": int(limit),
            },
            parent_id=self.turn_span_id,
            name="step_limit",
        )

    def call_repaired(self, shape, commands):
        """A tool call in another dialect (or a broken ```run block) was read and rewritten as a
        ```run block before running."""
        attrs = {"call.shape": shape or "", "call.commands": len(commands or [])}
        if self.debug:
            attrs["call.argv"] = self._t("\n".join(" ".join(c) for c in commands or []))
        self._event("call_repaired", attrs, parent_id=self.turn_span_id, name="call_repaired")

    def warning(self, stage, detail=""):
        """Something failed without stopping the turn (retrieval, indexing ...)."""
        self._ensure_trace_id()
        self._event(
            "warning",
            {"sallm.warning.stage": stage or "", "sallm.warning.detail": self._t(detail)},
            parent_id=self.turn_span_id,
            name=f"warning {stage}".strip(),
            error=True,
        )

    def rejected(self, raw, nudge=None):
        attrs = {"rejected.raw.chars": len(raw or "")}
        if self.debug:
            attrs["rejected.raw"] = self._t(raw or "")
            if nudge:
                attrs["nudge.text"] = self._t(nudge)
        self._event("rejected", attrs, parent_id=self.turn_span_id, name="rejected")

    def control(self, decision):
        """Emit a control/routing span (goal, skill action, retrieval query)."""
        decision = decision or {}
        if hasattr(decision, "__dict__") and not isinstance(decision, dict):
            decision = {
                "goal": getattr(decision, "goal", ""),
                "action": getattr(decision, "action", ""),
                "skill": getattr(decision, "skill", ""),
                "retrieval_query": getattr(decision, "retrieval_query", ""),
                "fallback": bool(getattr(decision, "fallback", False)),
            }
        attrs = {
            "gen_ai.operation.name": "control",
            "sallm.control.action": str(decision.get("action") or ""),
            "sallm.control.skill": str(decision.get("skill") or ""),
            "sallm.control.fallback": bool(decision.get("fallback")),
            "sallm.goal": str(decision.get("goal") or ""),
            "sallm.retrieval_query": str(decision.get("retrieval_query") or ""),
        }
        self._event(
            "control",
            attrs,
            parent_id=self.turn_span_id,
            name="control",
        )
        if self.metrics is not None:
            self.metrics.observe_control(
                action=attrs["sallm.control.action"],
                skill=attrs["sallm.control.skill"],
            )

    @staticmethod
    def _receipt_attrs(receipt) -> dict:
        if receipt is None:
            return {}
        if hasattr(receipt, "as_dict"):
            receipt = receipt.as_dict()
        if not isinstance(receipt, dict):
            return {}
        sections = {s.get("name"): s for s in (receipt.get("sections") or []) if isinstance(s, dict)}
        attrs = {
            "sallm.receipt.budget": int(receipt.get("budget") or 0),
            "sallm.receipt.total_tokens": int(receipt.get("total_tokens") or 0),
            "sallm.receipt.omitted_messages": int(receipt.get("omitted_messages") or 0),
            "sallm.receipt.fallbacks": list(receipt.get("fallbacks") or []),
            "sallm.retrieval.hits": len(receipt.get("retrieved") or []),
            "sallm.receipt.chars_per_token": float(receipt.get("chars_per_token") or 0),
        }
        if receipt.get("prompt_tokens") is not None:
            attrs["sallm.receipt.prompt_tokens"] = int(receipt["prompt_tokens"])
        for name in ("system", "retrieval", "history"):
            sec = sections.get(name) or {}
            attrs[f"sallm.receipt.{name}_tokens"] = int(sec.get("tokens") or 0)
            if sec.get("note"):
                attrs[f"sallm.receipt.{name}_note"] = str(sec.get("note"))
        return attrs

    @staticmethod
    def _stack_attrs(stack, goal="") -> dict:
        frames: list[dict] = []
        for f in stack or []:
            if hasattr(f, "skill"):
                frames.append(
                    {
                        "skill": f.skill,
                        "depth": getattr(f, "depth", len(frames)),
                        "note": getattr(f, "note", "") or "",
                    }
                )
            elif isinstance(f, dict):
                frames.append(
                    {
                        "skill": f.get("skill") or "",
                        "depth": f.get("depth", len(frames)),
                        "note": f.get("note") or "",
                    }
                )
        active = frames[-1]["skill"] if frames else ""
        return {
            "sallm.goal": goal or "",
            "sallm.active_skill": active,
            "sallm.stack.depth": len(frames),
            "sallm.stack": frames,
            "sallm.stack.path": " > ".join(f["skill"] for f in frames),
        }

    def turn_end(
        self,
        answer,
        metrics,
        messages,
        stopped=None,
        *,
        stack=None,
        goal="",
        receipt=None,
        control_decision=None,
        gated_chunks: int = 0,
        extract_miss_flush: bool = False,
    ):
        metrics = metrics or {}
        end_ns = _now_ns()
        start_ns = self._turn_start_ns or end_ns
        attrs = {
            "gen_ai.operation.name": "invoke_agent",
            "answer.chars": len(answer or ""),
            "gen_ai.usage.input_tokens": metrics.get("prompt_tokens", 0),
            "gen_ai.usage.output_tokens": metrics.get("completion_tokens", 0),
            "gen_ai.usage.total_tokens": metrics.get("total_tokens", 0),
            "elapsed_ms": metrics.get("elapsed_ms", 0.0),
            "sallm.memory.gated_chunks": int(gated_chunks or 0),
            "sallm.extract.miss_flush": bool(extract_miss_flush),
            **self._context_attrs(messages),
            **self._stack_attrs(stack, goal=goal),
            **self._receipt_attrs(receipt),
        }
        if control_decision is not None:
            if hasattr(control_decision, "action"):
                attrs["sallm.control.action"] = str(control_decision.action or "")
                attrs["sallm.control.skill"] = str(control_decision.skill or "")
            elif isinstance(control_decision, dict):
                attrs["sallm.control.action"] = str(control_decision.get("action") or "")
                attrs["sallm.control.skill"] = str(control_decision.get("skill") or "")
        if stopped:
            attrs["stopped"] = stopped
        if self.debug:
            attrs["gen_ai.output"] = self._t(answer or "")
        # Single root span for the whole turn (OTLP + JSONL).
        self._event(
            "turn",
            attrs,
            parent_id=None,
            span_id=self.turn_span_id,
            name="ask",
            start_ns=start_ns,
            end_ns=end_ns,
            otlp=True,
            error=stopped == "error",
        )
        if self.metrics is not None:
            self.metrics.observe_turn(
                metrics,
                context_messages=len(messages or []),
            )
            self.metrics.observe_stack(
                depth=int(attrs.get("sallm.stack.depth") or 0),
                active_skill=str(attrs.get("sallm.active_skill") or ""),
                goal=str(attrs.get("sallm.goal") or ""),
            )
            self.metrics.observe_receipt(receipt)
        self.trace_id = None
        self.turn_span_id = None
        self._turn_start_ns = None
        self._llm_span_id = None
