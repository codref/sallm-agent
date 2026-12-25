"""LiteLLM / Ollama embedding adapter."""

from __future__ import annotations

from typing import Any

import httpx

from sallm import limits
from sallm.lazy import load_litellm
from sallm.models import DEFAULT_API_BASE, EmbeddingProfile, resolve_embedding_profile
from sallm.retry import DEFAULT_EMBED_TIMEOUT, call_with_retries


def embedding(**kwargs):
    """``litellm.embedding``, imported on the first call."""
    return load_litellm().embedding(**kwargs)


def _single_try_client(api_key, base_url):
    """OpenAI client that never retries by itself.

    LiteLLM reads ``max_retries=0`` as "default" for embeddings and sets 2 on the client, so
    a stalled server would cost three timeouts.
    """
    from openai import OpenAI

    class SingleTryOpenAI(OpenAI):
        @property
        def max_retries(self) -> int:
            return 0

        @max_retries.setter
        def max_retries(self, value: int) -> None:
            pass

    return SingleTryOpenAI(api_key=api_key, base_url=base_url)


class LiteLLMEmbedder:
    """Embed text via LiteLLM. Documents are unprefixed; callers compose queries.

    ``ollama/`` models are called directly: LiteLLM drops the timeout, the API key and the
    extra headers for them.
    """

    def __init__(self, profile: EmbeddingProfile | None = None, **overrides):
        self.profile = profile or resolve_embedding_profile(**overrides)
        self._dimensions = self.profile.dimensions
        self._openai: Any = None

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, text: str) -> list[float]:
        profile = self.profile
        timeout = float(profile.request_timeout or DEFAULT_EMBED_TIMEOUT)
        request = self._ollama if profile.model.startswith("ollama/") else self._litellm
        vec = call_with_retries(
            lambda: limits.current().request(
                lambda emit: request(text or "", limits.current().cap(timeout))
            ),
            retries=profile.request_retries,
            what=f"embedding call to {profile.model}",
        )
        vec = [float(x) for x in vec]
        if len(vec) != self._dimensions:
            raise ValueError(
                f"embedding length {len(vec)} != dimensions {self._dimensions}"
            )
        return vec

    def _ollama(self, text: str, timeout: float) -> list[float]:
        profile = self.profile
        url = (profile.api_base or DEFAULT_API_BASE).rstrip("/")
        if not url.endswith("/api/embed"):
            url += "/api/embed"
        headers = dict(profile.extra_headers or {})
        if profile.api_key:
            headers.setdefault("Authorization", f"Bearer {profile.api_key}")
        response = httpx.post(
            url,
            json={"model": profile.model.removeprefix("ollama/"), "input": [text]},
            headers=headers,
            timeout=timeout,
        )
        if response.is_error:
            raise httpx.HTTPStatusError(
                f"{url} answered {response.status_code}: {response.text[:200]}",
                request=response.request,
                response=response,
            )
        return response.json()["embeddings"][0]

    def _litellm(self, text: str, timeout: float) -> list[float]:
        profile = self.profile
        kwargs: dict = {
            "model": profile.model,
            "input": [text],
            "api_base": profile.api_base,
            "timeout": timeout,
            "max_retries": 0,
        }
        if profile.api_key:
            kwargs["api_key"] = profile.api_key
        if profile.extra_headers:
            kwargs["extra_headers"] = dict(profile.extra_headers)
        if profile.model.startswith("openai/"):
            if self._openai is None:
                self._openai = _single_try_client(profile.api_key, profile.api_base)
            kwargs["client"] = self._openai
        return embedding(**kwargs).data[0]["embedding"]


def make_embed_fn(model: str, api_base: str, dimensions: int):
    """Return a plain ``embed(text) -> list[float]`` callable over LiteLLM."""
    embedder = LiteLLMEmbedder(
        resolve_embedding_profile(
            model=model, api_base=api_base, dimensions=dimensions
        )
    )
    return embedder.embed
