"""``sallm doctor`` and ``sallm sessions``, the live display, and the long evaluation."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from typer.testing import CliRunner

from sallm import list_sessions
from sallm.cli import display
from sallm.cli.chat import app
from sallm.cli.doctor import FAIL, OK, WARN, check_state, check_window
from sallm.cli.live import LiveTurn
from sallm.evaluation import growth, long_scenario
from sallm.evaluation.runner import ScenarioRun, TurnRecord
from sallm.models import ModelProfile
from sallm.prom import SessionMetrics
from sallm.server import scale_prompt
from sallm.state import SessionRepository
from tests.fakes import Model, durable_agent

runner = CliRunner()


@pytest.fixture
def ollama(monkeypatch):
    """A small Ollama server: two models, embeddings of four numbers."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"models": [{"name": "chat:4b"}, {"name": "embed:latest"}]})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self._send({"embeddings": [[1.0, 0.0, 0.0, 0.0]]})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr("sallm.llm.complete", lambda **_: {"content": "ready"})
    monkeypatch.setattr("sallm.server.served_window", lambda *a, **k: 8192)
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _doctor(base, *args):
    return runner.invoke(app, ["doctor", "--api-base", base, *args])


def test_doctor_finds_nothing_wrong(ollama, tmp_path):
    result = _doctor(
        ollama, "-m", "ollama/chat:4b", "--embedding-model", "ollama/embed",
        "--embedding-dimensions", "4", "--state-path", str(tmp_path / "new" / "s.db"),
    )
    assert result.exit_code == 0 and "✗" not in result.output
    assert "chat:4b is installed" in result.output and "8192 tokens" in result.output
    assert not (tmp_path / "new").exists()  # it only looks


def test_doctor_names_the_command_that_helps(ollama):
    result = _doctor(ollama, "-m", "ollama/other", "--embedding-model", "ollama/embed")
    assert result.exit_code == 1
    assert "ollama pull other" in result.output
    assert "--embedding-dimensions 4" in result.output
    result = _doctor("http://127.0.0.1:9")
    assert result.exit_code == 1 and "ollama serve" in result.output


def test_doctor_checks_the_state_file(tmp_path):
    path = tmp_path / "s.db"
    repo = SessionRepository(path)
    assert [c.state for c in check_state(str(path))] == [OK]
    repo.m.SchemaMeta.update(value="99").execute()
    repo.close()
    assert "newer" in check_state(str(path))[0].text
    (tmp_path / "junk.db").write_text("not a database at all")
    assert check_state(str(tmp_path / "junk.db"))[0].state == FAIL


def test_doctor_warns_about_the_window(monkeypatch):
    for window, state in ((None, WARN), (2048, WARN), (32768, OK)):
        monkeypatch.setattr("sallm.server.served_window", lambda *a, _w=window, **k: _w)
        assert check_window("ollama/m", "http://x").state == state
    assert check_window("openai/gpt", "http://x") is None


def _stored(tmp_path):
    model = Model(["ok"], facts='{"facts":[{"text":"The badge is 4417.","source_message_ids":[1]}]}')
    with model.installed():
        agent = durable_agent(tmp_path)
        agent.ask("My badge is 4417.")
    return agent


def test_sessions_command(tmp_path):
    _stored(tmp_path).close()
    state = str(tmp_path / "state.db")
    listed = runner.invoke(app, ["sessions", "--state-path", state])
    assert listed.exit_code == 0 and " s " in listed.output
    exported = json.loads(runner.invoke(app, ["sessions", "--state-path", state, "--export", "s"]).output)
    assert exported["memories"][0]["text"] == "The badge is 4417."
    assert [m["role"] for m in exported["messages"]] == ["user", "assistant"]
    refused = runner.invoke(app, ["sessions", "--state-path", state, "--delete", "s"], input="n\n")
    assert refused.exit_code == 1 and len(list_sessions(state)) == 1
    done = runner.invoke(app, ["sessions", "--state-path", state, "--delete", "s", "--yes"])
    assert done.exit_code == 0 and list_sessions(state) == []
    for args in (["--export", "nobody"], ["--delete", "nobody", "--yes"]):
        assert runner.invoke(app, ["sessions", "--state-path", state, *args]).exit_code == 2
    assert runner.invoke(app, ["sessions", "--state-path", str(tmp_path / "no.db")]).exit_code == 2


def test_memory_commands_in_the_chat(tmp_path, capsys):
    agent = _stored(tmp_path)
    display.print_facts(agent)
    display.edit_facts(agent, "/correct", "1 The badge is 5520.")
    display.edit_facts(agent, "/correct", "1")
    display.edit_facts(agent, "/forget", "77")
    display.edit_facts(agent, "/forget", "2 all")
    out = capsys.readouterr().out
    assert "4417" in out and "now 2: The badge is 5520." in out and "usage:" in out
    assert "no memory 77" in out and "removed 2 facts" in out
    assert agent.memories() == []


def test_the_live_display_shows_no_control_characters():
    class Status:
        def update(self, text):
            self.text = text.plain

    status = Status()
    live = LiveTurn(None, status)
    live({"type": "status", "stage": "model", "step": 1})
    live({"type": "text", "text": "Hel\x1b[2Jlo", "step": 1})
    assert status.text.startswith("writing") and "Hel\\x1b[2Jlo" in status.text
    live({"type": "discard", "step": 1})
    assert "Hel" not in status.text
    live({"type": "tool_start", "command": ["rm", "a b"], "step": 1})
    assert status.text.startswith("running rm 'a b'")


def test_metrics_are_served_to_this_computer_only():
    metrics = SessionMetrics("s")
    host, port = metrics.start_server(port=0)[:2]
    assert host == "127.0.0.1"
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
        assert resp.status == 200


def test_a_long_session_asks_for_what_it_told():
    scenario = long_scenario(300)
    assert scenario == long_scenario(300) and len(scenario.turns) == 300
    known: dict[str, str] = {}
    for turn in scenario.turns:
        place = next((p for p in known if p in turn.text), None)
        if turn.expect is not None:
            assert place is not None and turn.expect.contains == ((known[place],),)
            assert known[place] not in turn.expect.absent
        elif "door code" in turn.text:
            from sallm.evaluation.long_session import _PLACES

            place = next(p for p in _PLACES if p in turn.text)
            known[place] = next(w.strip(".") for w in turn.text.split() if w.strip(".").isdigit())
    with pytest.raises(ValueError):
        long_scenario(5)


def test_growth_is_reported_by_stretch():
    turns = [
        TurnRecord(i, "ask", "q", seconds=i, largest_prompt=100 * i, quality=1.0 if i % 2 else 0.0,
                   source="memory" if i % 2 else "missing")
        for i in range(1, 9)
    ]
    rows = growth([ScenarioRun("long", [], 1, turns)], parts=2)
    assert [r["turns"] for r in rows] == ["1-4", "5-8"]
    assert rows[1]["largest_prompt"] == 800 and rows[0]["right"] == 2 and rows[1]["from_memory"] == 2


def test_scaling_the_prompt_budget():
    small = ModelProfile()
    large = scale_prompt(small, 4 * small.prompt_budget)
    assert large.recent_history_tokens == 4 * small.recent_history_tokens
    assert large.retrieval_tokens == 4 * small.retrieval_tokens
    assert large.max_output_tokens == small.max_output_tokens
