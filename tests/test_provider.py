import json
import socket
from datetime import date

import pytest

BLOCKS = {
    "briefing": "Handoffs waiting on you (1 open)",
    "superseded": "SUPERSEDED: trust the dated fact",
    "funnel": "<funnel>\nKeyed facts:\n- pricing.pro@2026-12-10: US$ 59\nTop docs:\n- #2cf6a2 decisions/pro.md\n  - a line of the entry\n</funnel>",
}


def recall(**blocks):
    return {"result": {"content": [], "structuredContent": {"blocks": blocks}}}


# --- recall ---

def test_the_first_message_brings_what_waits_and_the_next_ones_only_what_relates(server, start):
    provider = start()
    server.reply = recall(**BLOCKS)

    first = provider.prefetch("How much is the Pro plan?")
    assert first == "\n\n".join([BLOCKS["superseded"], BLOCKS["funnel"], BLOCKS["briefing"]])
    assert provider.recall_status().count == 2  # one fact and one entry, not the entry's own list

    second = provider.prefetch("And who decided it?")
    assert BLOCKS["briefing"] not in second and BLOCKS["funnel"] in second

    provider.on_session_switch("session-2", reset=True)
    assert BLOCKS["briefing"] in provider.prefetch("What is left to do?")


def test_a_new_workspace_says_once_that_it_is_empty(server, start):
    provider = start()
    server.reply = recall(identity="## You here", firstMemory="This workspace is empty.")
    assert provider.prefetch("How much is the Pro plan?") == "This workspace is empty."
    assert provider.recall_status() is None
    assert provider.prefetch("And who decided it?") == ""


def test_nothing_is_added_when_the_memory_has_nothing(server, start):
    provider = start()
    server.reply = recall(identity="## You here")
    assert provider.prefetch("Write a haiku about the sea") == ""
    assert provider.recall_status() is None


@pytest.mark.parametrize("message", ["", "ok", "thanks!", "/help"])
def test_a_message_with_no_question_sends_nothing(server, start, message):
    assert start().prefetch(message) == ""
    assert server.calls == []


def test_recall_off_sends_nothing(server, start):
    assert start(settings={"recall": "off"}).prefetch("How much is the Pro plan?") == ""
    assert server.calls == []


def test_a_long_message_is_cut_before_it_leaves(plugin, server, start):
    start().prefetch("a" * 50_000)
    assert len(server.calls[0][1]["arguments"]["message"]) == plugin.MAX_MESSAGE


def test_a_long_memory_is_cut_before_it_reaches_the_model(plugin, server, start):
    server.reply = recall(funnel="- " + "a" * 50_000)
    assert len(start().prefetch("How much is the Pro plan?")) == plugin.MAX_RECALL


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_message_goes_on_when_the_server_fails(server, start, status):
    server.status = status
    assert start().prefetch("How much is the Pro plan?") == ""


def test_a_message_goes_on_when_the_server_is_silent(plugin, start, monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as silent:
        monkeypatch.setattr(plugin, "WORKSPACE_URL", f"http://127.0.0.1:{silent.getsockname()[1]}/mcp")
        monkeypatch.setattr(plugin, "RECALL_TIMEOUT", 0.2)
        assert start().prefetch("How much is the Pro plan?") == ""


def test_a_refused_token_is_told_once(server, start):
    server.status = 401
    provider = start(token="vbm_wrong")
    assert "hermes memory setup" in provider.prefetch("How much is the Pro plan?")
    assert provider.prefetch("And who decided it?") == ""
    assert len(server.calls) == 1


# --- tools ---

def test_every_tool_reaches_its_server_tool_with_its_arguments(server, start):
    provider = start()
    server.reply["result"]["structuredContent"] = {"facts": []}
    calls = [
        ("valorbrain_search", {"query": "Pro plan", "limit": 3}, "memory_retrieve"),
        ("valorbrain_open", {"file": "#2cf6a2"}, "get"),
        ("valorbrain_facts_on", {"as_of": "2026-10-01", "pattern": "pricing.%", "limit": 9}, "keyed_facts_as_of"),
        ("valorbrain_save", {"type": "decision", "title": "Pro plan", "content": "Ana decided it."}, "memory_store"),
        ("valorbrain_handoff", {"action": "list"}, "team_handoff"),
    ]
    for name, arguments, server_tool in calls:
        assert "result" in json.loads(provider.handle_tool_call(name, arguments))
        assert server.calls[-1][1] == {"name": server_tool, "arguments": arguments}


def test_a_search_without_a_limit_asks_for_what_the_model_was_told(server, start):
    provider = start()
    search = next(tool for tool in provider.get_tool_schemas() if tool["name"] == "valorbrain_search")
    provider.handle_tool_call("valorbrain_search", {"query": "Pro plan", "limit": None, "other": 1})
    limit = search["parameters"]["properties"]["limit"]["default"]
    assert server.calls[-1][1]["arguments"] == {"query": "Pro plan", "limit": limit}


def test_a_fact_is_the_users_only_with_the_users_words(server, start):
    provider = start()
    fact = {"fact_key": "pricing.pro", "fact_value": "US$ 59"}

    provider.handle_tool_call("valorbrain_record_fact", fact)
    assert server.calls[-1][1]["arguments"] == {**fact, "as_of": date.today().isoformat(), "authority": "agent"}

    said = {**fact, "as_of": "2026-12-10", "human_order": "make Pro 59 dollars"}
    provider.handle_tool_call("valorbrain_record_fact", said)
    assert server.calls[-1][1]["arguments"] == {**said, "authority": "human"}

    provider.handle_tool_call("valorbrain_record_fact", {**fact, "human_order": "", "authority": "human"})
    assert server.calls[-1][1]["arguments"]["authority"] == "agent"


def test_an_entry_and_the_facts_are_given_in_a_form_the_model_can_read(server, start):
    provider = start()

    server.reply = {"result": {"content": [{"type": "resource", "resource": {"uri": "x", "text": "# Pro plan"}}]}}
    assert json.loads(provider.handle_tool_call("valorbrain_open", {"file": "#2cf6a2"})) == {"result": "# Pro plan"}

    # A search also sends the facts apart. What the model needs is the whole text, with the entries.
    server.reply = {"result": {"content": [{"type": "text", "text": "Found 2 results"}],
                               "structuredContent": {"facts": [{"fact_key": "a", "fact_value": "b", "as_of": "c"}]}}}
    assert json.loads(provider.handle_tool_call("valorbrain_search", {"query": "x"})) == {"result": "Found 2 results"}

    row = {"id": "1", "tenant_id": "2", "fact_key": "pricing.pro", "fact_value": "US$ 59", "as_of": "2026-12-10",
           "authority": "agent", "source_agent": "codex", "evidence": None}
    said = {**row, "authority": "human", "evidence": "pricing meeting", "contestado": ["#2cf6a2 (2026-12-20)"]}
    server.reply = {"result": {"content": [], "structuredContent": {
        "facts": [row, said], "warnings": ["pricing.pro and pricing.pro_plan disagree"], "hint": "Result capped at 2 of 9 facts."}}}
    assert json.loads(provider.handle_tool_call("valorbrain_facts_on", {"as_of": "2026-12-23"}))["result"] == (
        "- pricing.pro = US$ 59 (since 2026-12-10; recorded by codex)\n"
        "- pricing.pro = US$ 59 (since 2026-12-10; stated by a person; pricing meeting; contested by #2cf6a2 (2026-12-20))\n"
        "pricing.pro and pricing.pro_plan disagree\n"
        "Result capped at 2 of 9 facts.")

    server.reply = {"result": {"content": [], "structuredContent": {"facts": []}}}
    assert "No recorded fact" in provider.handle_tool_call("valorbrain_facts_on", {"as_of": "2020-01-01"})


def test_the_model_reads_why_a_call_failed(server, start):
    provider = start()

    server.reply = {"result": {"isError": True, "content": [{"type": "text", "text": "title is too short"}]}}
    assert json.loads(provider.handle_tool_call("valorbrain_save", {"title": "a"})) == {"error": "title is too short"}

    server.reply = {"error": {"code": -32602, "message": "Tool get not found"}}
    assert "Tool get not found" in provider.handle_tool_call("valorbrain_open", {"file": "x"})

    server.status, server.headers = 429, {"retry-after": "17"}
    assert "17 seconds" in provider.handle_tool_call("valorbrain_search", {"query": "x"})


def test_an_answer_sent_as_an_event_is_read(server, start):
    server.as_event = True
    assert json.loads(start().handle_tool_call("valorbrain_search", {"query": "x"})) == {"result": "ok"}


# --- who is calling ---

def test_calls_carry_the_token_and_the_agent(server, start):
    start(agent_identity="Código & Testes").handle_tool_call("valorbrain_search", {"query": "x"})
    headers = server.calls[0][0]
    assert headers["authorization"] == "Bearer vbm_test"
    assert headers["x-source-agent"] == "hermes-codigo-testes"
    assert "x-run-kind" not in headers


def test_a_scheduled_run_says_so(server, start):
    start(agent_identity="default", agent_context="cron").handle_tool_call("valorbrain_search", {"query": "x"})
    assert server.calls[0][0]["x-source-agent"] == "hermes"
    assert server.calls[0][0]["x-run-kind"] == "routine"


# --- demo and settings ---

def test_the_demo_only_reads_and_never_sends_the_token(server, start):
    provider = start(settings={"memory": "demo"})
    assert {tool["name"] for tool in provider.get_tool_schemas()} == {
        "valorbrain_search", "valorbrain_open", "valorbrain_facts_on"}
    assert "made-up" in provider.system_prompt_block()

    assert provider.prefetch("How much is the Pro plan?") == ""
    assert "Unknown tool" in provider.handle_tool_call("valorbrain_save", {"title": "x"})
    assert server.calls == []

    provider.handle_tool_call("valorbrain_search", {"query": "x"})
    assert "authorization" not in server.calls[0][0]


def test_it_is_available_with_a_token_or_in_the_demo(start):
    assert start(token="vbm_test").is_available()
    assert not start(token="").is_available()
    assert start(token="", settings={"memory": "demo"}).is_available()


def test_setup_keeps_the_settings_it_does_not_ask_for(start, tmp_path):
    provider = start(settings={"recall": "off"})
    provider.save_config({"memory": "demo"}, str(tmp_path))
    assert json.loads((tmp_path / "valorbrain" / "config.json").read_text()) == {"recall": "off", "memory": "demo"}


def test_the_panel_and_the_setup_ask_for_the_same_things(plugin, monkeypatch):
    import importlib.util

    from conftest import ROOT

    spec = importlib.util.spec_from_file_location("valorbrain_config_schema", ROOT / "config_schema.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fields = {field.key: field for field in module.CONFIG_SCHEMA.fields}
    memory, token = plugin.ValorBrainMemoryProvider().get_config_schema()
    assert fields["memory"].allowed_values() == set(memory["choices"])
    assert fields["token"].env_key == token["env_var"]
