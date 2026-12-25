"""Reply schemas for the JSON calls, and servers that refuse them."""

from __future__ import annotations

import pytest

from sallm import llm
from sallm.control import Controller, MemoryExtractor
from sallm.models import ModelProfile
from sallm.prompt import DEFAULT_PROFILE_PATH, CompiledProfile
from tests.fakes import Model, durable_agent
from tests.test_think import _fake_litellm_response


FACTS = '{"facts":[{"text":"a","source_message_ids":[1]}]}'


@pytest.fixture
def server(monkeypatch):
    """Records requests. ``server.refuse`` is raised for requests with a schema."""

    class Server:
        refuse: Exception | None = None
        requests: list[dict] = []
        content = FACTS

        def __call__(self, **kwargs):
            self.requests.append(kwargs)
            if self.refuse is not None and "response_format" in kwargs:
                raise self.refuse
            return _fake_litellm_response(self.content)

    out = Server()
    out.requests = []
    monkeypatch.setattr("sallm.llm.completion", out)
    monkeypatch.setattr(llm, "_no_schema", set())
    return out


def extract(profile):
    facts, _ = MemoryExtractor(profile).extract(transcript_snippet="", valid_message_ids={1})
    return [f.text for f in facts]


def test_extraction_sends_a_schema_to_ollama_and_the_controller_does_not(server):
    assert extract(ModelProfile()) == ["a"]
    schema = server.requests[0]["response_format"]["json_schema"]["schema"]
    assert "facts" in schema["properties"]
    Controller(ModelProfile()).decide(
        user_text="hi", goal="", active_skill="converse", skill_descriptions=""
    )
    assert "response_format" not in server.requests[1]


def test_other_servers_get_a_schema_only_when_asked_for(server):
    extract(ModelProfile(model="openai/m"))
    extract(ModelProfile(model="openai/m", json_schema=True))
    extract(ModelProfile(json_schema=False))
    assert ["response_format" in r for r in server.requests] == [False, True, False]


def test_a_refused_schema_is_not_sent_again(server):
    refused = ValueError("this model does not support response_format")
    refused.status_code = 400
    server.refuse = refused
    assert extract(ModelProfile()) == ["a"]
    assert extract(ModelProfile()) == ["a"]
    assert ["response_format" in r for r in server.requests] == [True, False, False]


def test_other_errors_do_not_switch_the_schema_off(server):
    class AuthenticationError(Exception):
        status_code = 401

    server.refuse = AuthenticationError("bad key")
    with pytest.raises(AuthenticationError):
        extract(ModelProfile())
    assert llm._no_schema == set()


def test_thinking_under_a_schema_is_retried_without_it(monkeypatch):
    """llama.cpp lets Gemma 4 think under a schema, although ``think`` is off."""
    cut = _fake_litellm_response(content="", reasoning="Thinking Process: 1.")
    good = _fake_litellm_response(content=FACTS)
    requests = []

    def completion(**kwargs):
        requests.append(kwargs)
        return cut if len(requests) == 1 else good

    monkeypatch.setattr("sallm.llm.completion", completion)
    assert extract(ModelProfile()) == ["a"]
    assert ["response_format" in r for r in requests] == [True, False]


def test_unreadable_facts_are_a_warning_and_read_again_next_turn(tmp_path):
    fact = '{"facts":[{"text":"The code is 42.","source_message_ids":[1]}]}'
    replies = ["Sure! Here are the facts.", fact]
    model = Model(["Noted.", "ok"], facts=lambda text: replies.pop(0))
    with model.installed():
        agent = durable_agent(tmp_path)
        first = agent.ask("The code is 42.")
        second = agent.ask("Thanks.")
    assert "not readable JSON" in first["warnings"][0]
    assert second["warnings"] == []
    assert "The code is 42." in model.extract_prompts[1].split("(new)")[-1]
    assert [text for text, _ in agent.repo.list_derived("s")] == ["The code is 42."]


def test_a_profile_file_can_set_it():
    data = CompiledProfile.load(DEFAULT_PROFILE_PATH)
    data.budgets = {"json_schema": False, "chars_per_token": 3}
    profile = data.apply_budgets(ModelProfile())
    assert profile.json_schema is False and profile.chars_per_token == 3.0
