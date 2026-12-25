"""What a local sallm-server tells a client: the context window it serves.

sallm-server (an Ollama-compatible server) gives each conversation its own
KV slot when the request carries ``X-Session-Id``, and reports the window it
serves in ``/api/show`` (``context_window``). Plain Ollama has neither; then
nothing here changes anything.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import urllib.request
from dataclasses import replace
from urllib.parse import urlsplit

from .models import ModelProfile

logger = logging.getLogger(__name__)

SESSION_HEADER = "X-Session-Id"
# sallm estimates tokens as chars/4, which undercounts Italian and code.
WINDOW_SPARE = 2048
# LiteLLM provider prefixes in front of the server's own model name.
_PREFIXES = ("ollama_chat/", "ollama/", "openai/")

_windows: dict[tuple[str, str], int | None] = {}


def is_local(api_base: str | None) -> bool:
    """True for loopback and private-network hosts: our own servers, where
    sending a conversation id leaks nothing."""
    host = (urlsplit(api_base or "").hostname or "").lower()
    if host in ("localhost",) or host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def server_model(model: str) -> str:
    """``openai/gemma4:26b`` -> ``gemma4:26b`` (the name the server knows)."""
    for prefix in _PREFIXES:
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


def _root(api_base: str) -> str:
    base = api_base.rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def served_window(api_base: str, model: str, *, timeout: float = 2.0) -> int | None:
    """The context window the server serves for ``model``; None if it does
    not say (plain Ollama, a cloud API, the server down). Cached per process."""
    key = (_root(api_base), server_model(model))
    if key in _windows:
        return _windows[key]
    window = None
    try:
        req = urllib.request.Request(
            f"{key[0]}/api/show",
            json.dumps({"model": key[1]}).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            value = json.load(resp).get("context_window")
        if isinstance(value, int) and value > 0:
            window = value
    except Exception as exc:  # noqa: BLE001 - any failure means "not known"
        logger.debug("no context window from %s for %s: %s", key[0], key[1], exc)
    _windows[key] = window
    return window


def scale_prompt(profile: ModelProfile, prompt_budget: int) -> ModelProfile:
    """``profile`` with another prompt budget; history and retrieval change in proportion."""
    scale = prompt_budget / profile.prompt_budget
    return replace(
        profile,
        prompt_budget=prompt_budget,
        recent_history_tokens=int(profile.recent_history_tokens * scale),
        retrieval_tokens=int(profile.retrieval_tokens * scale),
        history_step_tokens=int(profile.history_step_tokens * scale),
    )


def fit_to_window(profile: ModelProfile, window: int, spare: int = WINDOW_SPARE) -> ModelProfile:
    """Shrink the budgets so prompt + reply fit in ``window`` (never grows them).

    The reply keeps its budget while the prompt can keep at least half of
    the window; beyond that both shrink. History and retrieval shrink with
    the prompt budget, in proportion.
    """
    room = window - spare
    if room <= 0 or profile.prompt_budget + profile.max_output_tokens <= room:
        return profile
    output = min(profile.max_output_tokens, room // 2) if profile.max_output_tokens > room - room // 2 \
        else profile.max_output_tokens
    prompt = min(profile.prompt_budget, room - output)
    fitted = replace(scale_prompt(profile, prompt), max_output_tokens=output)
    logger.info(
        "budgets fitted to the server's %d-token window: prompt %d -> %d, reply %d -> %d",
        window, profile.prompt_budget, prompt, profile.max_output_tokens, output,
    )
    return fitted
