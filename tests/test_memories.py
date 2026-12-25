"""Listing, correcting, forgetting and sharing memories, and managing sessions."""

from __future__ import annotations

import json

import pytest

from sallm import Agent, list_sessions
from sallm.state import SessionRepository
from sallm.state.repository import ERASED_TEXT
from tests.fakes import Embedder, Model, durable_agent
from tests.test_memory_vector import InMemoryVectorStore


class DeletingStore(InMemoryVectorStore):
    def delete(self, ids):
        for i in ids:
            self._rows.pop(i, None)


def _fact(text, message):
    return json.dumps({"facts": [{"text": text, "source_message_ids": [message]}]})


def _texts(store):
    return sorted(r.text for r in store._rows.values())


@pytest.fixture(params=[DeletingStore, InMemoryVectorStore])
def store(request):
    return request.param(8)


def _told(tmp_path, store, **kwargs):
    """An agent that was told two things."""
    model = Model(["Noted: 4417.", "Noted: tea."])
    agent = durable_agent(tmp_path, store=store, **kwargs)
    with model.installed():
        model.facts = _fact("The badge number is 4417.", 1)
        agent.ask("My badge number is 4417, remember it.")
        model.facts = _fact("The user likes tea.", 3)
        agent.ask("And I like tea in the morning.")
    return agent


def test_memories_are_listed_and_corrected(tmp_path, store):
    agent = _told(tmp_path, store)
    badge, tea = agent.memories()
    assert (badge.text, badge.messages, badge.session, badge.shared) == (
        "The badge number is 4417.", [1], "s", False,
    )
    new = agent.correct_memory(badge.id, " The badge number is 5520. ")
    assert [m.text for m in agent.memories()] == ["The user likes tea.", "The badge number is 5520."]
    assert agent.memories(include_replaced=True)[0].replaced_by == new.id
    assert "The badge number is 5520." in _texts(store)
    # Not retrieved any more, and the old message is marked as out of date.
    hits, _ = agent._retrieve("badge number", "")
    shown = {h.text: h.metadata.get("corrected_by") for h in hits}
    assert "The badge number is 4417." not in shown
    with pytest.raises(ValueError, match="already replaced"):
        agent.correct_memory(badge.id, "x")
    with pytest.raises(ValueError, match="empty"):
        agent.correct_memory(tea.id, " ")
    assert agent.correct_memory(tea.id, "the user likes TEA").id == tea.id
    with pytest.raises(KeyError):
        agent.correct_memory(999, "x")


def test_forgetting_removes_the_fact_its_history_and_its_passage(tmp_path, store):
    agent = _told(tmp_path, store)
    badge = agent.memories()[0]
    new = agent.correct_memory(badge.id, "The badge number is 5520.")
    out = agent.forget_memory(new.id)
    assert out == {"facts": 2, "passages": 1, "messages": 0, "still_in_messages": [1]}
    assert _texts(store) == ["And I like tea in the morning.", "The user likes tea."]
    assert [m.text for m in agent.memories(include_replaced=True)] == ["The user likes tea."]
    assert "4417" in agent.messages[1]["content"]


def test_erasing_the_messages_too(tmp_path, store):
    agent = _told(tmp_path, store)
    out = agent.forget_memory(agent.memories()[0].id, erase_messages=True)
    assert out["messages"] == 2 and out["still_in_messages"] == []
    said = [m["content"] for m in agent.messages[1:]]
    assert said == [ERASED_TEXT, ERASED_TEXT, "And I like tea in the morning.", "Noted: tea."]
    everything = json.dumps(agent.export_memory())
    assert "4417" not in everything and "tea" in everything


def test_a_waiting_extraction_cannot_bring_it_back(tmp_path):
    agent = _told(tmp_path, DeletingStore(8))
    agent.extracts.enqueue(1)
    agent.forget_memory(agent.memories()[0].id)
    assert agent.extracts.pending_count() == 0


def test_nothing_is_lost_when_the_index_fails(tmp_path):
    store = DeletingStore(8)
    agent = _told(tmp_path, store)
    badge = agent.memories()[0]
    working, store.delete = store.delete, lambda ids: 1 / 0
    with pytest.raises(ZeroDivisionError):
        agent.forget_memory(badge.id)
    assert agent.memories()[0] == badge
    store.delete = working
    assert agent.forget_memory(badge.id)["facts"] == 1
    # A correction made while the embedder is down is kept and indexed later.
    agent.embedder.down = True
    agent.correct_memory(agent.memories()[0].id, "The user likes coffee.")
    agent.embedder.down = False
    agent._flush_index()
    assert "The user likes coffee." in _texts(store)


def test_memory_calls_need_a_stored_open_idle_agent(tmp_path):
    with pytest.raises(RuntimeError, match="state_path"):
        Agent(model="openai/m", fit_window=False).memories()
    agent = _told(tmp_path, DeletingStore(8))
    agent._limit = object()
    with pytest.raises(RuntimeError, match="turn is running"):
        agent.forget_memory(1)
    agent._limit = None
    agent.close()
    with pytest.raises(RuntimeError, match="closed"):
        agent.memories()


# --- sessions ----------------------------------------------------------------------------


def test_sessions_are_listed_and_deleted(tmp_path):
    store = DeletingStore(8)
    agent = _told(tmp_path, store)
    other = Agent(
        model="openai/m", state_path=tmp_path / "state.db", session_id="other",
        embedder=Embedder(), vector_store=store,
    )
    (tmp_path / "media" / "s").mkdir(parents=True)
    found = {s.id: s for s in list_sessions(tmp_path / "state.db")}
    assert (found["s"].messages, found["s"].facts, found["other"].messages) == (4, 2, 0)
    assert [s.id for s in other.sessions()] == [s.id for s in agent.sessions()]
    with pytest.raises(ValueError, match="in use"):
        agent.delete_session("s")
    assert other.delete_session("s") is True and other.delete_session("s") is False
    assert _texts(store) == [] and not (tmp_path / "media" / "s").exists()
    assert list_sessions(tmp_path / "missing.db") == []
    assert not (tmp_path / "missing.db").exists()


@pytest.mark.parametrize("name", ["..", ".", "../other", "a/../..", "/etc"])
def test_a_session_id_never_reaches_other_folders(tmp_path, name):
    home = tmp_path / "app"
    (home / "media").mkdir(parents=True)
    (home / "other").mkdir()
    (home / "keep.txt").write_text("x")
    (home / "other" / "keep.txt").write_text("x")
    agent = Agent(
        model="openai/m", state_path=home / "state.db", session_id=name,
        embedder=Embedder(), vector_store=DeletingStore(8),
    )
    agent.clear()
    assert (home / "keep.txt").exists() and (home / "other" / "keep.txt").exists()
    assert (home / "state.db").exists() and (home / "media").exists()


# --- shared memory -----------------------------------------------------------------------


def _member(tmp_path, store, session, shared="ann", **kwargs):
    return Agent(
        model="openai/m", state_path=tmp_path / "state.db", session_id=session,
        embedder=Embedder(), vector_store=store, shared_memory=shared, **kwargs,
    )


def test_a_fact_is_found_in_another_session_and_names_it(tmp_path):
    store = DeletingStore(8)
    model = Model(["ok", "It is 4417.", "ok"])
    with model.installed():
        first = _member(tmp_path, store, "monday")
        model.facts = _fact("The badge number is 4417.", 1)
        first.ask("My badge number is 4417.")
        model.facts = '{"facts":[]}'
        second = _member(tmp_path, store, "friday")
        result = second.ask("What is my badge number?")
        prompt = "\n".join(str(m["content"]) for m in model.chat_prompts[-1])
        # The fact is shared; the message is not.
        assert "from another conversation: monday]\nThe badge number is 4417." in prompt
        assert "My badge number is 4417." not in prompt
        assert result["receipt"]["retrieved"][0]["session"] == "monday"
        [memory] = second.memories()
        assert memory.shared and memory.session == "monday"
        # Other names, and agents without one, see nothing.
        model.answers = ["?", "?"]
        for stranger in (_member(tmp_path, store, "x", "bob"), _member(tmp_path, store, "y", None)):
            stranger.ask("What is my badge number?")
            assert "4417" not in str(model.chat_prompts[-1]) and stranger.memories() == []


def test_shared_facts_are_corrected_and_forgotten_everywhere(tmp_path):
    store = DeletingStore(8)
    model = Model(outdated="1")
    with model.installed():
        first, second = _member(tmp_path, store, "a"), _member(tmp_path, store, "b")
        model.facts = _fact("The badge number is 4417.", 1)
        first.ask("My badge number is 4417.")
        model.facts = _fact("The badge number is 5520.", 3)
        second.ask("My badge number is 5520 now.")
        assert [m.text for m in first.memories()] == ["The badge number is 5520."]
        # The old message of the first session is marked.
        hits, _ = first._retrieve("badge", "")
        old = next(h for h in hits if "4417" in h.text)
        assert old.metadata["corrected_by"] == ["The badge number is 5520."]
        out = first.forget_memory(first.memories()[0].id)
        assert out["facts"] == 2 and out["passages"] == 2 and _texts(store) == []
        assert second.memories() == []


def test_shared_memory_outlives_its_sessions(tmp_path):
    store = DeletingStore(8)
    model = Model()
    with model.installed():
        first = _member(tmp_path, store, "a")
        model.facts = _fact("The badge number is 4417.", 1)
        first.ask("My badge number is 4417.")
        first.clear()
        assert len(first.memories()) == 1
        shared = next(s for s in first.sessions() if s.shared)
        assert shared.id == "shared:ann" and shared.facts == 1


def test_shared_memory_can_be_deleted_while_in_use(tmp_path):
    store = DeletingStore(8)
    model = Model()
    with model.installed():
        agent = _member(tmp_path, store, "a")
        assert _member(tmp_path, store, "b", None).delete_session("shared:ann")
        model.facts = _fact("The badge number is 4417.", 1)
        assert agent.ask("My badge number is 4417.")["warnings"] == []
        assert [m.text for m in agent.memories()] == ["The badge number is 4417."]


def test_shared_memory_needs_a_name(tmp_path):
    with pytest.raises(ValueError, match="name"):
        _member(tmp_path, DeletingStore(8), "a", " ")
    with pytest.raises(ValueError, match="name"):
        _member(tmp_path, DeletingStore(8), "a", True)
    with pytest.raises(ValueError, match="state_path"):
        Agent(model="openai/m", shared_memory="ann")
    with pytest.raises(ValueError, match="reserved"):
        _member(tmp_path, DeletingStore(8), "shared:ann")


def test_a_schema_4_file_gets_the_origin_column(tmp_path):
    path = tmp_path / "state.db"
    repo = SessionRepository(path)
    repo.ensure_session("s")
    repo.add_derived("s", "Old fact.", [1])
    repo.db.execute_sql("ALTER TABLE derivedmemory DROP COLUMN origin")
    repo.m.SchemaMeta.update(value="4").execute()
    repo.close()
    again = SessionRepository(path)
    [fact] = again.list_facts("s")
    assert fact.origin == "s" and again.m.SchemaMeta.get().value == "5"


def test_lance_deletes_single_rows(tmp_path):
    from sallm import LanceVectorStore, VectorQuery, VectorRecord

    store = LanceVectorStore(tmp_path / "v", dimensions=2)
    store.delete(["none"])
    store.upsert([VectorRecord(i, i, [1.0, 0.0], "s") for i in ("a", "b'c")])
    store.delete(["b'c"])
    assert [h.id for h in store.search(VectorQuery([1.0, 0.0], session_id="s"))] == ["a"]
