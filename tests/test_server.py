"""Talking to a local sallm-server: X-Session-Id and the served window."""

from __future__ import annotations

import http.server
import json
import threading
from dataclasses import replace

import pytest

from sallm import server
from sallm.agent import Agent
from sallm.models import ModelProfile, react_kwargs


@pytest.fixture
def show_server():
    """Answers /api/show like sallm-server (context_window) or Ollama (none)."""
    asked = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            asked.append((self.path, body["model"]))
            out = {"details": {}} if body["model"] == "plain:1" else {"context_window": 16384}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    server._windows.clear()
    yield f"http://127.0.0.1:{srv.server_port}", asked
    srv.shutdown()
    server._windows.clear()


def test_is_local():
    for base in ("http://localhost:11434", "http://127.0.0.1:11434/v1", "http://192.168.1.5:11434",
                 "http://10.0.0.2", "http://box.local:11434", "http://[::1]:11434"):
        assert server.is_local(base), base
    for base in ("https://openrouter.ai/api/v1", "https://opencode.ai/zen/v1", "http://8.8.8.8", "", None):
        assert not server.is_local(base), base


def test_server_model():
    assert server.server_model("openai/gemma4:26b") == "gemma4:26b"
    assert server.server_model("ollama_chat/qwen4:35b-a3b") == "qwen4:35b-a3b"
    assert server.server_model("hf.co/org/model:Q4") == "hf.co/org/model:Q4"


def test_served_window(show_server):
    base, asked = show_server
    assert server.served_window(base + "/v1", "openai/gemma4:26b") == 16384
    assert server.served_window(base, "ollama_chat/gemma4:26b") == 16384  # cached: same server, same model
    assert asked == [("/api/show", "gemma4:26b")]
    assert server.served_window(base, "plain:1") is None  # plain Ollama: no field
    assert server.served_window("http://127.0.0.1:9", "x:1", timeout=0.5) is None  # nothing listening


def test_fit_to_window():
    large = ModelProfile(prompt_budget=22528, max_output_tokens=8192, recent_history_tokens=11000,
                         retrieval_tokens=6000, history_step_tokens=3000)
    assert server.fit_to_window(large, 32768) is large  # pawn's large profile fits 32k as sized
    assert server.fit_to_window(large, 65536) is large  # never grows
    small = server.fit_to_window(large, 16384)
    room = 16384 - server.WINDOW_SPARE
    assert small.prompt_budget + small.max_output_tokens <= room
    assert small.max_output_tokens == room // 2  # the reply gives way once the prompt would get < half
    assert small.recent_history_tokens < 11000 and small.retrieval_tokens < 6000
    roomy = server.fit_to_window(replace(large, max_output_tokens=2048), 22000)
    assert roomy.max_output_tokens == 2048 and roomy.prompt_budget == 22000 - server.WINDOW_SPARE - 2048


def test_session_header_only_on_react_calls():
    p = ModelProfile(extra_headers={"User-Agent": "pawn"}, session_id_header="conv-1")
    assert react_kwargs(p, max_tokens=10)["extra_headers"] == {"User-Agent": "pawn", "X-Session-Id": "conv-1"}
    assert p.complete_kwargs(max_tokens=10)["extra_headers"] == {"User-Agent": "pawn"}  # helpers
    assert "extra_headers" not in react_kwargs(ModelProfile(), max_tokens=10)


def test_agent_local_server(show_server):
    base, _ = show_server
    a = Agent(model="openai/gemma4:26b", api_base=base + "/v1", session_id="conv-7",
              profile=ModelProfile(model="openai/gemma4:26b", api_base=base + "/v1",
                                   prompt_budget=22528, max_output_tokens=8192))
    assert a.profile.session_id_header == "conv-7"
    assert a.profile.prompt_budget + a.profile.max_output_tokens <= 16384 - server.WINDOW_SPARE
    assert a.controller.profile.complete_kwargs(max_tokens=5).get("extra_headers") is None
    off = Agent(model="openai/gemma4:26b", api_base=base + "/v1", session_id="c", send_session_id=False,
                fit_window=False, profile=ModelProfile(prompt_budget=22528, max_output_tokens=8192))
    assert off.profile.session_id_header is None and off.profile.prompt_budget == 22528


def test_agent_remote_provider_gets_neither(monkeypatch):
    monkeypatch.setattr(server, "served_window", lambda *a, **k: pytest.fail("asked a remote host"))
    a = Agent(model="openai/deepseek/deepseek-v4", api_base="https://openrouter.ai/api/v1", session_id="c")
    assert a.profile.session_id_header is None
