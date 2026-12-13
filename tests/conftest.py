import pytest


@pytest.fixture(autouse=True)
def _no_server_probe(request, monkeypatch):
    """Unit tests never ask a real server for its context window (the e2e
    tests talk to the live server anyway)."""
    if not request.module.__name__.rsplit(".", 1)[-1].startswith("test_e2e") and \
            request.module.__name__.rsplit(".", 1)[-1] != "test_server":
        monkeypatch.setattr("sallm.server.served_window", lambda *a, **k: None)
