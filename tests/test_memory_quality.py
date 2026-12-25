"""What gets stored once, what gets replaced, and what is worth retrieving."""

from __future__ import annotations

import json

import pytest

from sallm import LanceVectorStore, Skill, SkillRegistry, VectorHit
from sallm.agent import INGEST_MAX_PARTS, INGEST_PART_CHARS
from sallm.control import ControlDecision, CorrectionChecker, ExtractedFact
from sallm.memory.query import select_hits
from sallm.memory.text import contains_key, text_key
from sallm.models import resolve_embedding_profile
from sallm.receipt import compile_prompt_messages
from sallm.skills import CONVERSE
from sallm.state import SessionRepository
from sallm.state.models import SCHEMA_VERSION
from sallm.state.repository import MAX_EXTRACT_ATTEMPTS, MAX_STACK_DEPTH
from sallm.turn import apply_stack_decision
from tests.fakes import Embedder, Model, durable_agent


def _facts(*items) -> str:
    return json.dumps({"facts": [{"text": t, "source_message_ids": ids} for t, ids in items]})


def _hit(id_, text, similarity=None, **kwargs):
    return VectorHit(id=id_, text=text, score=1.0, similarity=similarity, **kwargs)


# --- facts are stored once ---------------------------------------------------------------


def test_each_turn_is_extracted_once(tmp_path):
    model = Model(["a1", "a2", "a3"])
    with model.installed():
        agent = durable_agent(tmp_path)
        for text in ("The code is BLUE-1.", "Clouds are nice.", "Boats float."):
            agent.ask(text)
    first, second, third = (p.split("Transcript:")[1] for p in model.extract_prompts)
    assert "BLUE-1" in first
    context, new = third.split("(new)")
    assert "BLUE-1" in context and "BLUE-1" not in new
    assert "Boats float." in new and "a3" in new


def test_a_fact_that_cites_only_an_earlier_turn_is_dropped(tmp_path):
    model = Model(facts=lambda _p: _facts(("The code is BLUE-1.", [1])))
    with model.installed():
        agent = durable_agent(tmp_path)
        for text in ("The code is BLUE-1.", "Clouds are nice.", "Boats float."):
            agent.ask(text)
    assert agent.repo.list_derived("s") == [("The code is BLUE-1.", [1])]


def test_a_repeated_fact_only_gains_a_source(tmp_path):
    facts = [
        _facts(("The code is BLUE-1.", [1])),
        _facts(("the code is BLUE-1", [3])),
    ]
    model = Model(facts=lambda _p: facts.pop(0))
    with model.installed():
        agent = durable_agent(tmp_path)
        agent.ask("The code is BLUE-1.")
        agent.ask("As I said, the code is BLUE-1.")
    assert agent.repo.list_derived("s") == [("The code is BLUE-1.", [1, 3])]


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("The port is 8080", "The port is 8081"),
        ("Ann manages Bob", "Bob manages Ann"),
        ("The code is BLUE-1", "The code is not BLUE-1"),
        ("Il codice è 1", "Il codice era 1"),
    ],
)
def test_different_facts_never_count_as_repeats(a, b):
    assert text_key(a) != text_key(b)


def test_contains_key_wants_one_run_of_whole_words():
    outer = text_key("Remember: the code is BLUE-1, please.")
    assert contains_key(outer, text_key("The code is BLUE-1."))
    assert not contains_key(outer, text_key("the code is BLUE"))
    assert not contains_key(outer, text_key("remember please"))
    assert not contains_key(outer, ())


# --- corrections -------------------------------------------------------------------------


def _corrected(tmp_path, second=("The door code is GREEN-2.", [3]), outdated="1", **kwargs):
    facts = [_facts(("The door code is BLUE-1.", [1])), _facts(second)]
    model = Model(facts=lambda _p: facts.pop(0) if facts else '{"facts":[]}', outdated=outdated)
    with model.installed():
        agent = durable_agent(tmp_path, **kwargs)
        agent.ask("The door code is BLUE-1.")
        result = agent.ask("Correction: the door code is GREEN-2.")
        agent.ask("Which code opens the door?")
    return agent, model, result


def test_a_correction_replaces_the_old_fact(tmp_path):
    agent, model, _ = _corrected(tmp_path)
    assert "1. The door code is BLUE-1.\n" in model.check_prompts[0]
    assert "New fact: The door code is GREEN-2." in model.check_prompts[0]
    assert [t for t, _ in agent.repo.list_derived("s")] == ["The door code is GREEN-2."]
    everything = agent.repo.list_facts("s", include_replaced=True)
    assert [(f.text, f.replaced_by) for f in everything] == [
        ("The door code is BLUE-1.", 2),
        ("The door code is GREEN-2.", None),
    ]
    # The old fact is no longer retrieved.
    assert not any(
        h.text == "The door code is BLUE-1." and h.metadata.get("kind") == "derived"
        for h in [*agent._last_hits, *agent._last_spares]
    )


@pytest.mark.parametrize(
    ("second", "outdated", "asked"),
    [
        (("The cat is called Tom.", [3]), "1", False),  # shares no word: not even asked
        (("The door code is now RED-3.", [3, 4]), "1", False),  # the user never said RED-3
        (("The door code is GREEN-2.", [3]), "0", True),
        (("The door code is GREEN-2.", [3]), "7", True),  # no such fact
        (("The door code is GREEN-2.", [3]), "none of them", True),
        (("The door code is GREEN-2.", [3]), RuntimeError("down"), True),
    ],
)
def test_the_old_fact_stays_without_a_clear_answer(tmp_path, second, outdated, asked):
    agent, model, result = _corrected(tmp_path, second, outdated)
    assert len(agent.repo.list_derived("s")) == 2
    assert bool(model.check_prompts) is asked
    assert bool(result["warnings"]) is isinstance(outdated, Exception)


def test_a_correction_counts_when_only_the_confirmation_is_cited(tmp_path):
    agent, _, _ = _corrected(tmp_path, ("The door code is now GREEN-2.", [4]))
    assert [t for t, _ in agent.repo.list_derived("s")] == ["The door code is now GREEN-2."]


def _store(agent, text, source, *, said=None, place="s"):
    from sallm.facts import store_facts

    return store_facts(
        agent.repo, agent.indexer, place, [ExtractedFact(text, [source])], kind="derived",
        checker=CorrectionChecker(agent.profile), user_text=text if said is None else said,
        origin="s",
    )


def test_a_correction_replaces_every_wording_of_the_old_fact(tmp_path):
    """The agent repeats a fact in an answer, and it is stored again in other words."""

    def outdated(prompt):
        lines = [x for x in prompt.splitlines() if x[:1].isdigit() and "BLUE-1" in x]
        return lines[0][0] if lines and "GREEN-2" in prompt else "0"

    model = Model(outdated=outdated)
    with model.installed():
        agent = durable_agent(tmp_path)
        _store(agent, "The door code for the cellar is BLUE-1.", 1)
        _store(agent, "The door code of the cellar is BLUE-1.", 2, said="Which code?")
        _store(agent, "The door code of the attic is RED-3.", 3)
        asked = len(model.check_prompts)
        written = _store(agent, "The door code of the cellar is GREEN-2.", 5)
    assert written.replaced == 2
    assert len(model.check_prompts) - asked == 3  # two found, then none left
    assert [t for t, _ in agent.repo.list_derived("s")] == [
        "The door code of the attic is RED-3.",
        "The door code of the cellar is GREEN-2.",
    ]


def test_a_corrected_fact_only_comes_back_if_the_user_says_it(tmp_path):
    model = Model(outdated="1")
    with model.installed():
        agent = durable_agent(tmp_path)
        _store(agent, "The door code for the cellar is BLUE-1.", 1)
        _store(agent, "The door code for the cellar is GREEN-2.", 3)
        # The agent got it wrong in an answer.
        _store(agent, "The door code of the cellar is BLUE-1.", 6, said="What is the door code?")
        assert [t for t, _ in agent.repo.list_derived("s")] == [
            "The door code for the cellar is GREEN-2."
        ]
        _store(agent, "The door code of the cellar is BLUE-1.", 7, said="It is BLUE-1 again.")
    assert [t for t, _ in agent.repo.list_derived("s")] == [
        "The door code of the cellar is BLUE-1."
    ]


@pytest.mark.parametrize("shared", [None, "team"])
def test_the_user_message_is_marked_when_only_the_confirmation_was_cited(tmp_path, shared):
    from sallm.facts import replaced_facts

    model = Model(outdated="1")
    with model.installed():
        agent = durable_agent(tmp_path, shared_memory=shared)
        place = agent.shared_session or "s"
        agent.ask("The door code is BLUE-1.")  # messages 1 and 2
        agent.ask("Is the door locked?")  # 3 and 4
        _store(agent, "The door code is BLUE-1.", 2, place=place)
        _store(agent, "The door code is BLUE-1", 4, place=place)  # the same fact, from an answer
        _store(agent, "The door code is GREEN-2.", 5, place=place)
        by_message = replaced_facts(agent.repo, place).by_message
    assert sorted(by_message) == [1, 2, 4]  # message 3 does not have the old value


def test_replacing_can_be_turned_off(tmp_path):
    agent, model, _ = _corrected(tmp_path, replace_corrected=False)
    assert len(agent.repo.list_derived("s")) == 2 and model.check_prompts == []


def test_the_extraction_prompt_does_not_mention_stored_facts(tmp_path):
    """Asking for more keys in the extraction reply made small models break its JSON."""
    _, model, _ = _corrected(tmp_path)
    assert not any("Stored facts" in p or "replaces" in p for p in model.extract_prompts)


def test_the_original_message_is_marked_as_corrected():
    from sallm import Agent, ModelProfile
    from sallm.prompt import Prompt

    hit = _hit("h", "Remember: the door code is BLUE-1.", source_id="1")
    marked = Agent._mark_corrected(hit, {1: ["The door code is GREEN-2."]})
    messages, _ = compile_prompt_messages(
        profile=ModelProfile(), prompt=Prompt(), recent_messages=[], hits=[marked]
    )
    # The note comes after the text: small models read past a note that stands before it.
    assert messages[-1]["content"].endswith(
        "BLUE-1.\n(Part of this is out of date. Now: The door code is GREEN-2.)"
    )
    # A long passage can lose its end to the budget, but not the note.
    long = _hit("h", "The door code is BLUE-1. " + "More text. " * 900, source_id="1")
    messages, _ = compile_prompt_messages(
        profile=ModelProfile(), prompt=Prompt(), recent_messages=[],
        hits=[Agent._mark_corrected(long, {1: ["The door code is GREEN-2."]})],
    )
    assert "Now: The door code is GREEN-2." in messages[-1]["content"]
    # A passage that already holds the newer fact needs no note.
    both = _hit("h", "Old: BLUE-1. The door code is GREEN-2.", source_id="1")
    assert Agent._mark_corrected(both, {1: ["The door code is GREEN-2."]}) is both


def test_memory_older_than_the_shown_history_says_so():
    from sallm import ModelProfile
    from sallm.messages import assistant, user
    from sallm.prompt import Prompt
    from sallm.receipt import MESSAGE_ID_KEY, OLDER_NOTE, TURN_QUESTION_KEY

    history = [
        {**user("They changed the door code. It is GREEN-2 now."), MESSAGE_ID_KEY: 40},
        assistant("Noted."),
        {**user("Which code?"), MESSAGE_ID_KEY: 42, TURN_QUESTION_KEY: True},
    ]
    hits = [
        _hit("old", "The door code is BLUE-1.", source_id="7"),
        _hit("new", "The attic is locked.", source_id="41"),
    ]

    def memory(messages):
        sent, _ = compile_prompt_messages(
            profile=ModelProfile(), prompt=Prompt(), recent_messages=messages, hits=hits
        )
        assert all(set(m) == {"role", "content"} or "sallm_turn_context" in m for m in sent)
        return next(m["content"] for m in sent if "[Retrieved memory]" in m["content"])

    old, new = memory(history).split("\n---\n")
    assert OLDER_NOTE in old and OLDER_NOTE not in new
    # Without a conversation above, there is nothing to compare with.
    assert OLDER_NOTE not in memory(history[-1:])


def test_a_fact_that_becomes_true_again_is_retrievable(tmp_path):
    from sallm.facts import replaced_facts, store_facts

    model = Model(outdated="1")
    with model.installed():
        agent = durable_agent(tmp_path)

        def store(text, source):
            store_facts(
                agent.repo, agent.indexer, "s", [ExtractedFact(text, [source])],
                kind="derived", checker=CorrectionChecker(agent.profile), user_text=text,
            )

        store("The door code is BLUE-1.", 1)
        store("The door code is GREEN-2.", 3)
        assert len(replaced_facts(agent.repo, "s").chunk_ids) == 1
        store("The door code is BLUE-1.", 5)
    assert [t for t, _ in agent.repo.list_derived("s")] == ["The door code is BLUE-1."]
    replaced = replaced_facts(agent.repo, "s")
    assert len(replaced.chunk_ids) == 1  # GREEN-2 only
    assert replaced.by_message == {3: ["The door code is BLUE-1."]}


# --- the queue ---------------------------------------------------------------------------


def test_queued_turns_are_all_read_in_batches(tmp_path):
    model = Model()
    with model.installed():
        agent = durable_agent(tmp_path, extract_mode="queue")
        for i in range(7):
            asked = agent.repo.append_message("s", role="user", content=f"question {i}")
            agent.repo.append_message("s", role="assistant", content=f"answer {i}")
            agent.repo.enqueue_extract("s", asked.id)
        assert agent.drain_extracts() == 7
        assert agent.drain_extracts() == 0
    assert len(model.extract_prompts) == 3  # 3 + 3 + 1 turns
    new = [p.split("(new)")[-1] for p in model.extract_prompts]
    for i in range(7):
        assert sum(f"question {i}" in part and f"answer {i}" in part for part in new) == 1


def test_a_failing_job_is_retried_then_given_up(tmp_path):
    with Model(facts=RuntimeError("down")).installed():
        agent = durable_agent(tmp_path, extract_mode="queue")
        asked = agent.repo.append_message("s", role="user", content="q")
        agent.repo.enqueue_extract("s", asked.id)
        for _ in range(MAX_EXTRACT_ATTEMPTS - 1):
            assert agent.drain_extracts() == 0
            assert agent.repo.count_pending_extracts("s") == 1
        agent.drain_extracts()
    assert agent.repo.count_pending_extracts("s") == 0


# --- retrieval ---------------------------------------------------------------------------


def _fact(id_, text, source="1"):
    return _hit(id_, text, source_id=source, metadata={"kind": "derived"})


def _message(id_, text, source="1"):
    return _hit(id_, text, source_id=source, metadata={"kind": "raw"})


def test_a_fact_and_its_short_message_take_one_place():
    message = _message("m", "I have already packed the tent for the trip.")
    fact = _fact("f", "The user has packed the tent.")
    other = _message("o", "The stove is packed too.", source="3")
    for hits in ([message, fact, other], [fact, message, other]):
        kept, skipped = select_hits(hits, 2)
        assert [h.id for h in kept] == ["m", "o"]
        assert skipped == [{"id": "f", "reason": "repeat"}]
    # Two facts of one message: both give way, the rest move up.
    second = _fact("f2", "The trip has a tent packed.")
    kept, _ = select_hits([fact, second, other, message], 4)
    assert [h.id for h in kept] == ["m", "o"]


def test_a_fact_that_adds_something_keeps_its_place():
    message = _message("m", "Our new contact there is Tobias Lang.")
    fact = _fact("f", "Tobias Lang is the new contact at the hosting company.")
    elsewhere = _fact("e", "There, Tobias Lang is our contact.", source="9")
    long = _message("l", "The tent is packed. " + "Something else. " * 50, source="5")
    packed = _fact("p", "The tent is packed for the user.", source="5")
    kept, skipped = select_hits([message, fact, elsewhere, long, packed], 9)
    assert [h.id for h in kept] == ["m", "f", "e", "l", "p"] and skipped == []


def test_select_hits_drops_unrelated_repeats_and_replaced():
    hits = [
        _hit("a", "Remember the code is BLUE-1.", 0.8),
        _hit("b", "The code is BLUE-1", 0.7),
        _hit("c", "Old fact", 0.6),
        _hit("d", "Weather is nice", 0.1),
        _hit("e", "a door diagram", 0.05, metadata={"modality": "image"}),
        _hit("f", "store without similarity"),
        _hit("g", "one too many", 0.9),
    ]
    kept, skipped = select_hits(hits, 3, min_similarity=0.25, exclude_ids={"c"})
    assert [h.id for h in kept] == ["a", "e", "f"]
    assert [(s["id"], s["reason"]) for s in skipped] == [
        ("b", "repeat"), ("c", "replaced"), ("d", "low_similarity"),
    ]


def test_minimum_similarity_is_only_set_for_measured_models():
    assert resolve_embedding_profile().min_similarity == 0.25
    assert resolve_embedding_profile("openai/other").min_similarity is None


def test_lance_reports_cosine_similarity(tmp_path):
    from sallm import VectorQuery, VectorRecord

    store = LanceVectorStore(tmp_path / "v", dimensions=2)
    store.upsert([
        VectorRecord(id="same", text="x", vector=[2.0, 0.0], session_id="s"),
        VectorRecord(id="other", text="y", vector=[0.0, 3.0], session_id="s"),
    ])
    hits = {h.id: h.similarity for h in store.search(VectorQuery(vector=[1.0, 0.0], session_id="s"))}
    assert hits["same"] == pytest.approx(1.0) and hits["other"] == pytest.approx(0.0)


class OneTopicEmbedder(Embedder):
    """Texts about the code point one way, everything else the other."""

    def embed(self, text):
        super().embed(text)
        return [1.0] + [0.0] * 7 if "code" in text else [0.0] * 7 + [1.0]


def test_miss_flush_fires_when_nothing_related_is_indexed(tmp_path):
    control = '{"goal":"g","action":"keep","skill":"converse","retrieval_query":"door code"}'
    model = Model(control=control)
    with model.installed():
        agent = durable_agent(
            tmp_path,
            extract_mode="queue",
            embedder=OneTopicEmbedder(),
            store=LanceVectorStore(tmp_path / "v", dimensions=8),
        )
        agent.ask("Boats float on water.")
        agent.ask("Which code opens the door?")
    assert agent._last_miss_flush is True
    assert agent.last_receipt.as_dict()["skipped_memory"][0]["reason"] == "low_similarity"


def test_memory_already_in_the_history_is_not_sent_twice(tmp_path):
    model = Model()
    with model.installed():
        agent = durable_agent(tmp_path)
        agent.ask("Remember the code is BLUE-1.")
        result = agent.ask("Tell me about clouds.")
    prompt = "\n".join(m["content"] for m in model.chat_prompts[-1])
    assert prompt.count("the code is BLUE-1") == 1
    assert result["receipt"]["skipped_memory"][-1]["reason"] == "in_history"
    assert result["receipt"]["retrieved"] == []


def test_a_hit_already_in_the_history_gives_its_place_to_the_next(tmp_path):
    from sallm import ModelProfile
    from sallm.messages import assistant, user
    from sallm.prompt import Prompt

    history = [user("The code is BLUE-1."), assistant("Noted."), user("And the door?")]
    messages, receipt = compile_prompt_messages(
        profile=ModelProfile(),
        prompt=Prompt(),
        recent_messages=history,
        hits=[_hit("seen", "The code is BLUE-1."), _hit("a", "The door is green.")],
        spare_hits=[_hit("b", "The roof is flat."), _hit("c", "The gate is old.")],
    )
    assert [r["id"] for r in receipt.retrieved] == ["a", "b"]
    assert receipt.skipped_memory == [{"id": "seen", "reason": "in_history"}]
    memory = next(m["content"] for m in messages if "[Retrieved memory]" in m["content"])
    assert "roof" in memory and "gate" not in memory and "BLUE-1" not in memory


@pytest.mark.parametrize("size", [100, 4_000, 60_000])
def test_long_spares_never_break_the_prompt_budget(size):
    from sallm import ModelProfile
    from sallm.messages import assistant, user
    from sallm.prompt import Prompt

    profile = ModelProfile(prompt_budget=1500, recent_history_tokens=1200, retrieval_tokens=1200)
    history = [user("The code is BLUE-1. " + "h " * 1500), assistant("Noted."), user("Door?")]
    messages, receipt = compile_prompt_messages(
        profile=profile, prompt=Prompt(), recent_messages=history,
        hits=[_hit("seen", "The code is BLUE-1.")], spare_hits=[_hit("b", "w " * size)],
    )
    assert receipt.total_tokens <= profile.prompt_budget
    assert messages[-1]["content"] == "Door?"


# --- remember() --------------------------------------------------------------------------


def test_long_ingest_is_read_in_parts(tmp_path):
    model = Model()
    text = "\n".join(f"line {i}" for i in range(2500)) + "\nTAIL-FACT"
    with model.installed():
        result = durable_agent(tmp_path).remember(text)
    assert result["parts"] == len(model.extract_prompts) > 1
    assert "TAIL-FACT" in model.extract_prompts[-1]
    assert result["skipped_chars"] == 0 and result["warnings"] == []
    joined = "".join(model.extract_prompts)
    assert all(f"line {i}\n" in joined for i in range(2500))


def test_ingest_beyond_the_limit_says_so(tmp_path):
    with Model().installed():
        result = durable_agent(tmp_path).remember("x" * (INGEST_PART_CHARS * INGEST_MAX_PARTS + 500))
    assert result["parts"] == INGEST_MAX_PARTS
    assert result["skipped_chars"] == 500
    assert "500 characters" in result["warnings"][0]


def test_ingest_survives_one_bad_part_but_not_all(tmp_path):
    answers = [RuntimeError("bad"), '{"facts":[]}']

    def next_answer(_prompt):
        item = answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    with Model(facts=next_answer).installed():
        agent = durable_agent(tmp_path)
        result = agent.remember("y" * (INGEST_PART_CHARS + 10))
        assert result["warnings"] == ["ingest: RuntimeError: bad"]
        answers[:] = [RuntimeError("bad")]
        with pytest.raises(RuntimeError):
            agent.remember("short")


# --- skills and schema -------------------------------------------------------------------


def test_switching_skills_does_not_grow_the_stack(tmp_path):
    names = [f"skill{i}" for i in range(12)]
    registry = SkillRegistry([CONVERSE, *(Skill(n, n) for n in names)])
    repo = SessionRepository(tmp_path / "s.db")
    repo.ensure_session("s")

    def push(name):
        return apply_stack_decision(repo, "s", ControlDecision("g", "push", name, ""), registry)

    for i in range(20):
        assert push(names[i % 2]) == names[i % 2]
    assert len(repo.stack("s")) <= 3
    for name in names:
        assert push(name) == name
        assert len(repo.stack("s")) <= MAX_STACK_DEPTH
    assert push("converse") == "converse"
    assert len(repo.stack("s")) == 1
    repo.close()


def test_version_3_file_gets_the_new_columns_and_keeps_its_rows(tmp_path):
    path = tmp_path / "old.db"
    repo = SessionRepository(path)
    repo.ensure_session("s")
    repo.add_derived("s", "code is 42", [1])
    repo.enqueue_extract("s", 1)
    repo.db.execute_sql("ALTER TABLE derivedmemory DROP COLUMN replaced_by")
    repo.db.execute_sql("ALTER TABLE pendingextract DROP COLUMN attempts")
    repo.m.SchemaMeta.update(value="3").execute()
    repo.close()

    repo = SessionRepository(path)
    meta = repo.m.SchemaMeta
    assert meta.get(meta.key == "version").value == str(SCHEMA_VERSION)
    assert repo.list_derived("s") == [("code is 42", [1])]
    job = repo.list_pending_extracts("s")[0]
    assert repo.note_extract_error(job.id) is False
    repo.close()


def test_failed_migration_leaves_the_file_as_it_was(tmp_path, monkeypatch):
    from sallm.state import migrations

    path = tmp_path / "old.db"
    repo = SessionRepository(path)
    repo.m.SchemaMeta.update(value="3").execute()
    repo.db.execute_sql("ALTER TABLE pendingextract DROP COLUMN attempts")
    repo.close()

    def broken(db, m):
        migrations._to_4(db, m)
        raise RuntimeError("half way")

    monkeypatch.setitem(migrations.MIGRATIONS, 4, broken)
    with pytest.raises(RuntimeError):
        SessionRepository(path)
    monkeypatch.undo()
    import sqlite3

    raw = sqlite3.connect(path)
    assert raw.execute("SELECT value FROM schemameta").fetchone() == ("3",)
    assert "attempts" not in [r[1] for r in raw.execute("PRAGMA table_info(pendingextract)")]
    raw.close()
    SessionRepository(path).close()
