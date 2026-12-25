"""LiteLLM completion wrapper — plain chat (no native tool schemas)."""

import logging
import math
import time
from contextlib import contextmanager
from contextvars import ContextVar

from . import limits
from .lazy import load_litellm
from .messages import DEFAULT_API_BASE, DEFAULT_MODEL
from .models import coerce_think, think_on
from .retry import DEFAULT_REQUEST_TIMEOUT, call_with_retries, is_timeout
from .streaming import is_stream, read_stream
from .tools.native import RUN_TOOL, fold_run_calls

logger = logging.getLogger(__name__)


def completion(**kwargs):
    """``litellm.completion``. LiteLLM takes about a second to import, so the first call does it."""
    return load_litellm().completion(**kwargs)


_LENGTH_STOPS = {"length", "max_tokens", "length_cutoff"}

# Profile ``think`` values that are not an Ollama flag. OpenRouter reads
# these from ``reasoning.effort``; ``none`` turns the trace off.
_REASONING_EFFORT = {
    "low": "low",
    "medium": "medium",
    "high": "high",
    "max": "max",
}

# OpenRouter allocates roughly this share of ``max_tokens`` to reasoning.
# Profile caps are treated as the *visible reply* budget; the wire cap is
# inflated so that share does not eat the reply.
_EFFORT_SHARE = {
    "minimal": 0.10,
    "low": 0.20,
    "medium": 0.50,
    "high": 0.80,
    "max": 0.95,
    "xhigh": 0.95,
}


# Servers and models that refused a reply schema: ``(api_base, model)``.
_no_schema: set[tuple[str, str]] = set()


# Optional per-call usage observer (see :func:`set_usage_hook`).
_usage_hook = None


def set_usage_hook(fn):
    """Install ``fn(event: dict)`` called once per LLM call, in the caller's thread.

    ``event`` has ``model``, ``api_base``, ``usage`` (prompt/completion/total/
    reasoning tokens), ``elapsed_ms``, ``finish_reason``, ``ok`` and ``error``
    (exception class name or ``None``). Pass ``None`` to remove it. The hook
    must be cheap; any exception it raises is logged and swallowed.
    """
    global _usage_hook
    _usage_hook = fn


_agent_hook: ContextVar = ContextVar("sallm_agent_usage_hook", default=None)


@contextmanager
def usage_hook(fn):
    """Also report the calls made inside the block to ``fn`` (see ``Agent(on_usage=...)``)."""
    token = _agent_hook.set(fn)
    try:
        yield
    finally:
        _agent_hook.reset(token)


def _report_usage(**event):
    for hook in (_usage_hook, _agent_hook.get()):
        if hook is None:
            continue
        try:
            hook(dict(event))
        except Exception:  # noqa: BLE001 - observers never break a call
            logger.debug("usage hook failed", exc_info=True)


class ThinkingTruncated(Exception):
    """Thinking left no user-visible reply.

    Either the trace used the whole output budget (``finish_reason`` is a
    length stop) or the model stopped after reasoning without writing a reply.
    :func:`complete` retries once before raising (see :func:`_retry_kwargs`).
    """

    def __init__(
        self,
        message: str,
        *,
        finish_reason=None,
        max_tokens=None,
        retried=False,
        reasoned=False,
        at_cap=False,
    ):
        super().__init__(message)
        self.reasoned = reasoned  # the reply had a reasoning trace
        self.at_cap = at_cap  # all of max_tokens was used, whatever finish_reason says
        self.finish_reason = finish_reason
        self.max_tokens = max_tokens
        self.retried = retried


def _truncation_message(cap, finish_reason, retried: bool, at_cap: bool = False) -> str:
    if at_cap or finish_reason in _LENGTH_STOPS:
        text = (
            f"thinking used the output budget (max_tokens={cap}) and left no reply; "
            "raise max_output_tokens or lower reasoning effort"
        )
    else:
        text = (
            f"the model stopped (finish={finish_reason or 'unknown'}, max_tokens={cap}) "
            "after reasoning without writing a reply"
        )
    if retried:
        text += " (retried once with less reasoning: still no reply)"
    return text


def _retry_kwargs(kwargs: dict, exc: "ThinkingTruncated") -> dict | None:
    """Kwargs for one more try after an empty reply, or None.

    Reasoning is turned off (models that require it clamp to ``low`` in
    :func:`prepare_completion_kwargs`), and a length stop also doubles the
    reply budget, since a mandatory trace may need the room.
    """
    retry = dict(kwargs)
    changed = False
    if think_on(retry.get("think")) or (retry.get("think") is None and exc.reasoned):
        retry["think"] = False
        changed = True
    if retry.get("json_schema") and exc.reasoned:
        # Some engines let the model think under a schema even with ``think`` off.
        del retry["json_schema"]
        changed = True
    if (exc.finish_reason in _LENGTH_STOPS or exc.at_cap) and retry.get("max_tokens"):
        retry["max_tokens"] = int(retry["max_tokens"]) * 2
        changed = True
    return retry if changed else None


def _ollama_chat_model(model: str) -> str:
    """The ``ollama_chat/`` id of an ``ollama/`` model: always Ollama's /api/chat.

    LiteLLM sends ``ollama/…`` to ``/api/generate`` with a generic prompt template. A model
    that thinks by default then does so unseen: no reasoning is reported, and a reply cut
    during the thinking comes back empty with ``finish_reason`` "stop". ``/api/chat`` uses the
    model's own template, honors ``think``, reports the reasoning and accepts images.
    """
    if model.startswith("ollama/") and not model.startswith("ollama_chat/"):
        return "ollama_chat/" + model[len("ollama/") :]
    return model


def _bare_model_id(model: str) -> str:
    """LiteLLM id without ``openai/`` prefix or OpenRouter ``:route`` suffix."""
    name = (model or "").strip()
    if name.startswith("openai/"):
        name = name[len("openai/") :]
    return name.split(":", 1)[0].lower()


def reasoning_mandatory(model: str) -> bool:
    """True when the host rejects ``reasoning.effort=none`` / ``enabled=false``.

    Z.ai GLM endpoints on OpenRouter (and bare ``glm-*`` ids on OpenCode Zen)
    require a reasoning trace; disabling it returns HTTP 400.
    """
    bare = _bare_model_id(model)
    leaf = bare.rsplit("/", 1)[-1]
    return leaf.startswith("glm")


def _effort_for_think(think) -> str | None:
    """Map a profile ``think`` value to an OpenRouter-style effort, or None."""
    value = coerce_think(think)
    if value is None or value is False:
        return None
    if value is True:
        return "medium"
    return _REASONING_EFFORT.get(str(value), "medium")


def wire_max_tokens(reply_budget: int, effort: str | None) -> int:
    """Inflate ``max_tokens`` so ``reply_budget`` remains after reasoning.

    Providers count reasoning against the same output cap. OpenRouter's
    effort levels claim roughly a fixed share of that cap; grow the wire
    limit so the visible reply still gets ``reply_budget`` tokens.
    """
    budget = max(int(reply_budget), 0)
    if not effort or effort == "none" or budget <= 0:
        return budget
    share = _EFFORT_SHARE.get(str(effort), 0.50)
    remaining = max(1.0 - float(share), 0.05)
    return max(budget, int(math.ceil(budget / remaining)))


def prepare_completion_kwargs(model: str, kwargs: dict) -> dict:
    """Adapt profile ``think`` to the provider that will actually run.

    Ollama keeps the ``think`` flag. OpenAI-compatible hosts (OpenRouter,
    DeepSeek) ignore that flag and think by default, which holds a
    non-streaming call until the whole trace is done. Those hosts get
    ``reasoning.effort`` instead, and ``think: false`` becomes ``none``.

    Profile ``max_tokens`` is the visible-reply budget. When reasoning is
    on, the wire cap is inflated so the trace does not consume that budget.
    Models that require reasoning (GLM) never get ``effort=none``; a disable
    request is clamped to ``low`` (with the same inflation) so control/JSON
    and caption calls still leave room for the reply.
    """
    out = dict(kwargs)
    if "think" not in out:
        return out
    think = out.pop("think")
    # Preserve intent for ThinkingTruncated after ``think`` is adapted away.
    out["_think_intent"] = think
    if model.startswith(("ollama/", "ollama_chat/")):
        out["think"] = think
        effort = _effort_for_think(think)
        if effort is not None and "max_tokens" in out:
            out["max_tokens"] = wire_max_tokens(int(out["max_tokens"]), effort)
        return out
    value = coerce_think(think)
    if value is False:
        effort = "none"
    elif value is True:
        effort = "medium"
    else:
        effort = _REASONING_EFFORT.get(str(value), "medium")
    if effort == "none" and reasoning_mandatory(model):
        effort = "low"
    if effort != "none" and "max_tokens" in out:
        out["max_tokens"] = wire_max_tokens(int(out["max_tokens"]), effort)
    extra = dict(out.get("extra_body") or {})
    reasoning: dict = {"effort": effort}
    if effort == "none":
        reasoning["enabled"] = False
    extra["reasoning"] = reasoning
    out["extra_body"] = extra
    return out


def _reasoning_text(choice) -> str:
    raw = (
        getattr(choice, "reasoning_content", None)
        or getattr(choice, "reasoning", None)
        or getattr(choice, "thinking", None)
        or ""
    )
    return raw if isinstance(raw, str) else (str(raw) if raw else "")


def _reasoning_token_count(usage_obj, reasoning: str) -> int:
    details = getattr(usage_obj, "completion_tokens_details", None)
    n = getattr(details, "reasoning_tokens", None) if details else None
    if n is not None:
        return int(n)
    return len(reasoning) // 4


def complete(model=None, messages=None, api_base=None, **kwargs):
    """Call litellm and return a plain dict with content, usage, timing.

    When reasoning leaves no visible reply, retries once with reasoning off
    (and a bigger budget after a length stop); raises :class:`ThinkingTruncated`
    when that try has no reply either.

    ``timeout`` (seconds, default :data:`~sallm.retry.DEFAULT_REQUEST_TIMEOUT`) ends a
    stalled request. ``retries`` is how often a connection error, rate limit or 5xx is
    tried again; a timeout never is.

    ``json_schema`` asks the server for a reply that follows this schema. A server that
    refuses it is asked again without one, and not sent a schema after that.

    ``stream`` asks for the reply in pieces; None means inside a turn on Ollama models, and
    whenever ``on_delta`` is given. ``on_delta(kind, text)`` gets ``"text"`` and ``"thinking"``
    pieces, and ``"restart"`` when a broken reply is requested again. The result is the same.
    """
    try:
        return _complete_once(model, messages, api_base, **kwargs)
    except ThinkingTruncated as exc:
        retry = _retry_kwargs(kwargs, exc)
        if retry is None:
            raise
        logger.warning("llm empty reply after reasoning (%s); retrying once", exc)
        try:
            out = _complete_once(model, messages, api_base, **retry)
        except ThinkingTruncated:
            out = None
        if out is None or not str(out.get("content") or "").strip():
            raise ThinkingTruncated(
                _truncation_message(exc.max_tokens, exc.finish_reason, True, exc.at_cap),
                finish_reason=exc.finish_reason,
                max_tokens=exc.max_tokens,
                retried=True,
                reasoned=exc.reasoned,
                at_cap=exc.at_cap,
            ) from exc
        return out


def _refused(exc: Exception) -> bool:
    """Whether the server answered that it does not accept the request (not that it failed)."""
    if is_timeout(exc):
        return False
    if getattr(exc, "status_code", None) in (400, 404, 415, 422):
        return True
    # LiteLLM reports some of Ollama's 400 answers as connection errors.
    text = str(exc).lower()
    return any(word in text for word in ("response_format", "schema", "grammar", "format"))


def _complete_once(model=None, messages=None, api_base=None, **kwargs):
    model = model or DEFAULT_MODEL
    api_base = api_base or DEFAULT_API_BASE
    messages = messages or []

    model = _ollama_chat_model(model)
    # Native run function (ModelProfile.native_run_tool): offered unless the caller sent its own tools.
    run_tool = bool(kwargs.pop("run_tool", False)) and not kwargs.get("tools")
    think_intent = kwargs.get("think")
    kwargs = prepare_completion_kwargs(model, kwargs)
    think_intent = kwargs.pop("_think_intent", think_intent)
    # Strip internal keys before they reach LiteLLM.
    call_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}
    if run_tool:
        call_kwargs["tools"] = [RUN_TOOL]
    retries = call_kwargs.pop("retries", None)
    if call_kwargs.get("timeout") is None:
        call_kwargs["timeout"] = DEFAULT_REQUEST_TIMEOUT
    # The provider client would also repeat timeouts; call_with_retries does the retrying.
    call_kwargs.setdefault("max_retries", 0)
    on_delta = call_kwargs.pop("on_delta", None)
    stream = call_kwargs.pop("stream", None)
    if stream is None:
        stream = on_delta is not None or (limits.in_turn() and model.startswith("ollama_chat/"))
    if stream:
        call_kwargs["stream"] = True
        call_kwargs.setdefault("stream_options", {"include_usage": True})
    schema = call_kwargs.pop("json_schema", None)
    if schema and (api_base, model) not in _no_schema:
        call_kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "schema": schema},
        }
    request_reasoning = (call_kwargs.get("extra_body") or {}).get("reasoning")
    request_effort = (
        request_reasoning.get("effort")
        if isinstance(request_reasoning, dict)
        else None
    )

    started = time.perf_counter()
    logger.info(
        "llm complete start model=%s max_tokens=%s reasoning=%s",
        model,
        call_kwargs.get("max_tokens"),
        request_reasoning if request_reasoning is not None else call_kwargs.get("think"),
    )

    delivered = False

    def deliver(item) -> None:
        nonlocal delivered
        kind, piece = item
        if on_delta is not None and piece:
            delivered = True
            on_delta(kind, piece)

    def ask(emit):
        response = completion(
            model=model,
            messages=messages,
            api_base=api_base,
            **{**call_kwargs, "timeout": limits.current().cap(call_kwargs["timeout"])},
        )
        return read_stream(response, emit) if is_stream(response) else response

    def attempt():
        nonlocal delivered
        if delivered:
            delivered = False
            on_delta("restart", "")
        return limits.current().request(ask, deliver)

    def request():
        return call_with_retries(
            attempt,
            retries=retries,
            what=f"llm call to {model}",
        )

    try:
        try:
            response = request()
        except Exception as exc:
            if "response_format" not in call_kwargs or not schema or not _refused(exc):
                raise
            logger.warning("%s refused a reply schema (%s); going on without", model, exc)
            del call_kwargs["response_format"]
            response = request()
            _no_schema.add((api_base, model))
    except Exception as exc:
        _report_usage(
            model=model,
            api_base=api_base,
            usage={},
            elapsed_ms=(time.perf_counter() - started) * 1000,
            finish_reason=None,
            ok=False,
            error=type(exc).__name__,
        )
        raise
    elapsed_ms = (time.perf_counter() - started) * 1000

    choice = response.choices[0].message
    content = choice.content or ""
    if run_tool:
        content = fold_run_calls(content, getattr(choice, "tool_calls", None))
    reasoning = _reasoning_text(choice)
    finish_reason = getattr(response.choices[0], "finish_reason", None)

    usage_obj = getattr(response, "usage", None)
    reasoning_tokens = _reasoning_token_count(usage_obj, reasoning)
    usage = {
        "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage_obj, "completion_tokens", 0) or 0,
        "total_tokens": getattr(usage_obj, "total_tokens", 0) or 0,
        "reasoning_tokens": reasoning_tokens,
    }

    _report_usage(
        model=model,
        api_base=api_base,
        usage=dict(usage),
        elapsed_ms=elapsed_ms,
        finish_reason=finish_reason,
        ok=True,
        error=None,
    )

    # Reasoning on + no visible reply: the trace ate max_tokens (or the
    # provider omitted finish_reason). JSON tasks disable think when the
    # host allows it; mandatory-reasoning models keep a minimum effort and
    # an inflated wire cap instead.
    empty = not str(content).strip()
    cap = call_kwargs.get("max_tokens")
    reasoned = bool(reasoning.strip())
    at_cap = bool(cap) and usage["completion_tokens"] >= int(cap)
    thinking = (
        think_on(think_intent)
        or think_on(call_kwargs.get("think"))
        or (request_effort not in (None, "none"))
        # Not asked for either way: many models think by default.
        or think_intent is None
        # Told not to, but it did.
        or reasoned
    )
    if thinking and empty and (finish_reason in _LENGTH_STOPS or reasoned or at_cap):
        raise ThinkingTruncated(
            _truncation_message(cap, finish_reason, False, at_cap),
            finish_reason=finish_reason,
            max_tokens=cap,
            reasoned=reasoned,
            at_cap=at_cap,
        )

    logger.info(
        "llm complete done model=%s elapsed_ms=%.0f finish=%s completion_tokens=%s",
        model,
        elapsed_ms,
        finish_reason,
        usage["completion_tokens"],
    )
    return {
        "content": content,
        "reasoning": reasoning or None,
        "finish_reason": finish_reason,
        "usage": usage,
        "elapsed_ms": elapsed_ms,
        "raw": response,
    }
