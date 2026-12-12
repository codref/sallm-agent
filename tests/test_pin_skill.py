"""Pinned skills (host slash commands) and non-auto skills."""

from __future__ import annotations

from unittest.mock import patch

from sallm import Agent, Skill, SkillRegistry
from sallm.skills import CONVERSE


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


TEAMS = Skill(
    name="teams",
    description="Send Teams messages.",
    prompt="Active skill: teams.",
    auto_select=False,
)


def test_registry_hides_non_auto_and_versions():
    reg = SkillRegistry([CONVERSE])
    v0 = reg.version
    reg.register(TEAMS)
    assert reg.version > v0
    assert "teams" in reg
    assert "teams" in reg.names()
    assert "teams" not in reg.descriptions()
    assert reg.unregister("teams") is True
    assert reg.unregister("converse") is False
    assert "teams" not in reg


def _run(tmp_path, pin):
    from tests.test_memory_vector import InMemoryVectorStore

    queue = [
        _llm('{"goal":"g","action":"keep","skill":"converse","retrieval_query":""}'),
        _llm("ok"),
        _llm('{"facts":[]}'),
    ]
    seen = []

    def take(**kwargs):
        seen.append(kwargs.get("messages") or [])
        return queue.pop(0) if queue else _llm("done")

    with patch("sallm.control.complete", side_effect=take), patch(
        "sallm.turn.complete", side_effect=take
    ):
        agent = Agent(
            tools={},
            state_path=tmp_path / "p.db",
            vector_store=InMemoryVectorStore(8),
            embedder=_Emb(),
            session_id="p1",
            max_steps=2,
            skills=SkillRegistry([CONVERSE, TEAMS]),
        )
        agent.ask("tell Marco hi", pin_skill=pin)
        return agent.repo.active_skill("p1")


def test_pin_skill_overrides_controller(tmp_path):
    assert _run(tmp_path, "teams") == "teams"


def test_unknown_pin_is_ignored(tmp_path):
    assert _run(tmp_path, "nope") == "converse"
