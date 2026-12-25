"""Timeouts, retries and credentials, against a real local HTTP server."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import pytest

from sallm import Agent, EmbeddingProfile, ModelProfile
from sallm.llm import complete
from sallm.memory.embedding import LiteLLMEmbedder
from sallm.memory.query import HyDE
from sallm.retry import is_timeout, is_transient
from sallm.trace import Tracer, otlp_http_sink

USER = [{"role": "user", "content": "q"}]


class Server:
    """Answers from a script: ``"ok"``, ``"stall"`` or an HTTP status."""

    def __init__(self, script=()):
        self.script = list(script)
        self.requests: list[tuple[str, dict, dict]] = []
        self.release = threading.Event()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/api/show"):  # LiteLLM looks up Ollama models
                    return self._send(200, {"model_info": {}, "template": ""})
                outer.requests.append((self.path, dict(self.headers), body))
                action = outer.script.pop(0) if outer.script else "ok"
                if action == "stall":
                    outer.release.wait(20)
                    action = 503
                if action != "ok":
                    return self._send(action, {"error": {"message": "nope"}})
                usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                if "embed" in self.path:
                    vector = [0.6, 0.8]
                    return self._send(200, {
                        "object": "list", "model": "m", "usage": usage, "embeddings": [vector],
                        "data": [{"object": "embedding", "index": 0, "embedding": vector}],
                    })
                message = {"role": "assistant", "content": "hello"}
                return self._send(200, {
                    "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                    "message": message, "done": True, "done_reason": "stop",
                    "prompt_eval_count": 1, "eval_count": 1, "usage": usage,
                })

            def _send(self, status, payload):
                data = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the client gave up

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.release.set()
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr("sallm.retry._BACKOFF", 0.01)
    srv = Server()
    yield srv
    srv.close()


MODELS = ["openai/m", "ollama_chat/m"]


@pytest.mark.parametrize("model", MODELS)
def test_a_stalled_server_ends_the_call_after_one_timeout(server, model):
    server.script = ["stall"] * 5
    started = time.monotonic()
    with pytest.raises(Exception) as caught:
        complete(model=model, messages=USER, api_base=server.url, api_key="k", timeout=0.5)
    assert is_timeout(caught.value)
    assert time.monotonic() - started < 5
    assert len(server.requests) == 1


@pytest.mark.parametrize("model", MODELS)
def test_a_passing_error_is_retried(server, model):
    server.script = [503, "ok"]
    out = complete(model=model, messages=USER, api_base=server.url, api_key="k")
    assert out["content"] == "hello"
    assert len(server.requests) == 2


def test_retries_are_limited_and_can_be_turned_off(server):
    server.script = [503] * 10
    with pytest.raises(Exception) as caught:
        complete(model="openai/m", messages=USER, api_base=server.url, api_key="k")
    assert is_transient(caught.value)
    assert len(server.requests) == 3
    with pytest.raises(openai.APIError):
        complete(model="openai/m", messages=USER, api_base=server.url, api_key="k", retries=0)
    assert len(server.requests) == 4


def test_a_rejected_request_is_not_retried(server):
    server.script = [401, 400]
    for _ in range(2):
        with pytest.raises((openai.AuthenticationError, openai.BadRequestError)):
            complete(model="openai/m", messages=USER, api_base=server.url, api_key="k")
    assert len(server.requests) == 2


def test_profile_sets_timeout_and_retries():
    kwargs = ModelProfile(request_timeout=2.5, request_retries=0).complete_kwargs(max_tokens=5)
    assert kwargs == {"max_tokens": 5, "timeout": 2.5, "retries": 0}


@pytest.mark.parametrize("model", ["openai/e", "ollama/e"])
def test_embedder_sends_credentials_and_times_out(server, model):
    profile = EmbeddingProfile(
        model=model, api_base=server.url, dimensions=2, api_key="KEY",
        extra_headers={"X-Team": "t"}, request_timeout=0.5,
    )
    server.script = [503, "ok", "stall"]
    embedder = LiteLLMEmbedder(profile)
    assert embedder.embed("x") == [0.6, 0.8]
    headers = {k.lower(): v for k, v in server.requests[-1][1].items()}
    assert headers["authorization"] == "Bearer KEY" and headers["x-team"] == "t"
    with pytest.raises(Exception) as caught:
        embedder.embed("x")
    assert is_timeout(caught.value)
    assert len(server.requests) == 3


def test_ollama_embedder_reports_a_missing_model_at_once(server):
    server.script = [404]
    embedder = LiteLLMEmbedder(EmbeddingProfile(api_base=server.url, dimensions=2))
    with pytest.raises(Exception, match="404.*nope"):
        embedder.embed("x")
    path, _, body = server.requests[0]
    assert path == "/api/embed" and body == {"model": "qwen3-embedding:0.6b", "input": ["x"]}
    assert len(server.requests) == 1


def test_hyde_sends_credentials_and_does_not_think(server):
    profile = ModelProfile(model="openai/m", api_base=server.url, api_key="KEY", think=True)
    passage, _ = HyDE(profile).expand("where is the door?")
    assert passage == "hello"
    _, headers, body = server.requests[-1]
    assert {k.lower(): v for k, v in headers.items()}["authorization"] == "Bearer KEY"
    assert body["reasoning"]["effort"] == "none"


def test_chat_credentials_reach_the_embedder_only_on_the_same_server():
    def embedding(api_base, **own):
        return Agent(
            model="openai/m", api_base="http://a/v1", api_key="KEY", tools={},
            embedding_profile=EmbeddingProfile(api_base=api_base, **own),
        ).embedding_profile

    assert embedding("http://a/v1").api_key == "KEY"
    assert embedding("http://b/v1").api_key is None
    assert embedding("http://a/v1", api_key="OWN").api_key == "OWN"


# --- trace export -------------------------------------------------------------------------


def test_a_stalled_collector_does_not_delay_the_agent(server):
    server.script = ["stall"] * 50
    sink = otlp_http_sink(server.url)
    tracer = Tracer(sink)
    started = time.monotonic()
    for _ in range(20):
        tracer.turn_start("q", [])
        tracer.turn_end("a", {}, [])
    assert time.monotonic() - started < 0.5
    assert sink.flush(timeout=0.05) is False


def test_spans_carry_status_and_package_version(server, capsys):
    from importlib.metadata import version

    sink = otlp_http_sink(server.url)
    tracer = Tracer(sink)
    tracer.turn_start("q", [])
    tracer.tool(name="good", command=["good"], returncode=0)
    tracer.tool(name="bad", command=["bad"], returncode=2)
    tracer.warning("retrieval", "down")
    tracer.turn_end("a", {}, [], stopped="error")
    assert sink.flush()
    spans = {}
    for path, _, body in server.requests:
        assert path == "/v1/traces"
        scope = body["resourceSpans"][0]["scopeSpans"][0]
        assert scope["scope"]["version"] == version("sallm-agent")
        spans[scope["spans"][0]["name"]] = scope["spans"][0]["status"]["code"]
    assert spans == {"tool good": 1, "tool bad": 2, "warning retrieval": 2, "ask": 2}


def test_collector_errors_are_reported_once(server, capsys):
    server.script = [500] * 5
    sink = otlp_http_sink(server.url)
    tracer = Tracer(sink)
    for _ in range(3):
        tracer.turn_start("q", [])
        tracer.turn_end("a", {}, [])
    assert sink.flush()
    assert capsys.readouterr().err.count("otlp emit failed") == 1
