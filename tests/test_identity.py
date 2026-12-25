"""Host identity, per-turn notes, and what the fact extractor reads."""

from __future__ import annotations

from unittest.mock import patch

from sallm import Agent
from sallm.extract_queue import EXTRACT_CLIP_CHARS, EXTRACT_WINDOW
from sallm.prompt import DEFAULT_IDENTITY, SYSTEM, Prompt


def _llm(content):
    return {
        "content": content,
        "reasoning": None,
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        "elapsed_ms": 1.0,
    }


class _Emb:
    dimensions = 8

    def embed(self, text: str):
        return [0.1] * 8


def test_identity_replaces_the_stock_line_and_comes_first():
    assert SYSTEM.startswith(DEFAULT_IDENTITY)
    text = Prompt(tools_text="t", identity="You are Bishop.", extra="EXTRA").system()
    assert text.startswith("You are Bishop.") and DEFAULT_IDENTITY not in text
    assert text.index("Bishop") < text.index("EXTRA")
    assert Prompt(tools_text="t").system().startswith(DEFAULT_IDENTITY)


def test_notes_stay_out_of_the_stable_system_text():
    with_notes = Prompt(tools_text="t", identity="Me.", notes="Now: noon.")
    without = Prompt(tools_text="t", identity="Me.")
    assert with_notes.system(include_turn=False) == without.system(include_turn=False)
    assert "Now: noon." in with_notes.turn_notes() and "Now: noon." in with_notes.system()


def _agent(tmp_path, **kw):
    from tests.test_memory_vector import InMemoryVectorStore

    return Agent(
        model="openai/fake",
        state_path=tmp_path / "state.db",
        session_id="s",
        embedder=_Emb(),
        vector_store=InMemoryVectorStore(),
        **kw,
    )


def _ask(agent, *turns):
    """Run turns against a scripted model; returns every prompt it was sent."""
    seen = []

    def take(**kwargs):
        text = "\n".join(str(m.get("content")) for m in kwargs.get("messages") or [])
        seen.append(text)
        if "facts" in text and "Transcript:" in text:
            return _llm('{"facts":[]}')
        if '"retrieval_query"' in text:
            return _llm('{"goal":"g","action":"keep","skill":"converse","retrieval_query":""}')
        return _llm("fine")

    names = ("sallm.turn.complete", "sallm.control.complete")
    with patch(names[0], side_effect=take), patch(names[1], side_effect=take):
        for text, kwargs in turns:
            agent.ask(text, **kwargs)
        extracted = agent.drain_extracts()
    return seen, extracted


def test_turn_notes_reach_the_model_but_not_the_memory(tmp_path):
    agent = _agent(tmp_path, identity="You are Bishop.", extract_mode="queue")
    seen, extracted = _ask(agent, ("hello", {"turn_notes": "PULSE NEWS"}), ("again", {}))
    answers = [t for t in seen if "You are Bishop." in t]
    assert "PULSE NEWS" in answers[0] and "PULSE NEWS" not in answers[-1]
    assert extracted >= 1 and agent.drain_extracts() == 0
    extracts = [t for t in seen if "Transcript:" in t]
    assert extracts and all("PULSE NEWS" not in t for t in extracts)
    assert all("PULSE NEWS" not in m.content for m in agent.repo.list_messages("s"))


def test_extractor_reads_chat_and_skips_tool_traffic(tmp_path):
    agent = _agent(tmp_path, extract_mode="queue")
    repo = agent.repo
    repo.ensure_session("s")
    repo.append_message("s", role="user", content="the old one")
    for i in range(EXTRACT_WINDOW - 1):
        repo.append_message("s", role="user", content=f"question {i}")
    repo.append_message("s", role="assistant", content="TOOL CALL", kind="tool")
    repo.append_message("s", role="tool", content="TOOL OUTPUT", kind="tool")
    last = "answer " + "y" * (EXTRACT_CLIP_CHARS + 50)
    repo.append_message("s", role="assistant", content=last)
    seen = []

    def take(**kwargs):
        seen.append(str(kwargs["messages"][0]["content"]))
        return _llm('{"facts":[]}')

    with patch("sallm.control.complete", side_effect=take):
        agent.extracts.run()
    assert "TOOL" not in seen[0] and "the old one" not in seen[0]
    assert "question 0" in seen[0] and "answer yyy" in seen[0]
    assert "y" * (EXTRACT_CLIP_CHARS + 1) not in seen[0]
