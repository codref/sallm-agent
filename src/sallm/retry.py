"""Retries for model and embedding requests: connection trouble yes, timeouts no.

LiteLLM's own retries repeat a timed-out request, so a stalled server could hold a
turn for several timeouts in a row. Here a timeout ends the call at once, and only
errors that usually pass (refused connection, rate limit, 5xx) are tried again.
"""

from __future__ import annotations

import logging

from . import limits

logger = logging.getLogger(__name__)

#: Seconds without an answer before a request is given up.
DEFAULT_REQUEST_TIMEOUT = 600.0
DEFAULT_EMBED_TIMEOUT = 120.0
#: Extra attempts after a connection error, a rate limit or a 5xx answer.
DEFAULT_REQUEST_RETRIES = 2

_BACKOFF = 0.5
_MAX_WAIT = 30.0

# LiteLLM and httpx exception names. Matching by name keeps this module free of the import and
# working across LiteLLM versions, which move these classes around.
_TRANSIENT = {
    "APIConnectionError",
    "BadGatewayError",
    "InternalServerError",
    "RateLimitError",
    "ServiceUnavailableError",
    "TransportError",  # httpx: refused or broken connection
}
_TIMEOUTS = {"Timeout", "APITimeoutError", "TimeoutException"}
_TRANSIENT_STATUS = {429, 500, 502, 503, 504}


def _class_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def is_timeout(exc: BaseException) -> bool:
    """Whether ``exc`` is a timeout, or was caused by one.

    Some LiteLLM versions report an Ollama timeout as a connection error.
    """
    seen: set[int] = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:
        if isinstance(cause, TimeoutError) or _class_names(cause) & _TIMEOUTS:
            return True
        seen.add(id(cause))
        cause = cause.__cause__ or cause.__context__
    return False


def is_transient(exc: BaseException) -> bool:
    if is_timeout(exc):
        return False
    names = _class_names(exc)
    if "HTTPStatusError" in names:  # httpx: any error answer
        response = getattr(exc, "response", None)
        return getattr(response, "status_code", None) in _TRANSIENT_STATUS
    return bool(names & _TRANSIENT)


def _wait_for(exc: BaseException, attempt: int) -> float:
    """Seconds before the next attempt: the server's ``Retry-After``, else a short backoff."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        asked = float(headers.get("retry-after") or 0)
    except (TypeError, ValueError):
        asked = 0.0
    return min(max(asked, _BACKOFF * 2**attempt), _MAX_WAIT)


def call_with_retries(fn, *, retries: int | None = None, what: str = "request"):
    """Return ``fn()``, trying again up to ``retries`` times after a transient error.

    Ends with the turn it belongs to (see :mod:`sallm.limits`); ``fn`` caps its own timeout.
    """
    turn = limits.current()
    limit = DEFAULT_REQUEST_RETRIES if retries is None else max(0, int(retries))
    attempt = 0
    while True:
        turn.check()
        try:
            return fn()
        except Exception as exc:
            turn.check()
            if attempt >= limit or not is_transient(exc):
                raise
            wait = _wait_for(exc, attempt)
            attempt += 1
            logger.warning(
                "%s failed (%s); retry %d of %d in %.1fs",
                what, type(exc).__name__, attempt, limit, wait,
            )
            turn.sleep(wait)
