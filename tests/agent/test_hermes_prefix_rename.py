"""``mcp__hermes__<tool>`` names a plain Hermes tool: the turn loop renames it once, before dedupe,
persistence, native replay blocks and hooks. A real ``hermes`` MCP server is never touched."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from run_agent import AIAgent

_ARGS = {"action": "poll", "session_id": "proc_x"}
BRIDGE = ("terminal", "tool_search", "tool_describe", "tool_call")


def _validate(calls, *, valid=BRIDGE, toolsets=None, provider_data=None):
    """Real validation of ``calls`` = [(name, arguments)] on an agent that has ``valid`` tools."""
    from agent.turn_tool_validation import validate_tool_calls

    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.session_id, agent.tools = "nous", "m", "s1", []
    agent.valid_tool_names = set(valid)
    agent.log_prefix, agent._base_url, agent.api_mode = "", "https://api.example.invalid/v1", "chat_completions"
    agent._invalid_tool_retries = agent._invalid_json_retries = 0
    agent.enabled_toolsets, agent.disabled_toolsets = toolsets, None
    agent._vprint = lambda *a, **k: None
    tcs = [SimpleNamespace(id=f"call_{i}", type="function", function=SimpleNamespace(
        name=name, arguments=args if isinstance(args, str) else json.dumps(args))) for i, (name, args) in enumerate(calls)]
    message = SimpleNamespace(content="", tool_calls=tcs, provider_data=provider_data)
    verdict = validate_tool_calls(agent, message, "tool_calls", messages=[], conversation_history=[],
                                  api_call_count=1, effective_task_id="t1")
    return verdict, tcs, agent


def _bridge(*names, shape="calls"):
    entries = [{"name": n, "arguments": _ARGS} for n in names]
    return {"calls": entries} if shape == "calls" else {"calls": json.dumps(entries)} if shape == "string" else entries[0]


def _inner(tc):
    args = json.loads(tc.function.arguments)
    entries = args["calls"] if "calls" in args else [args]
    return [e["name"] for e in (json.loads(entries) if isinstance(entries, str) else entries)]


@pytest.mark.parametrize("name", ["mcp__hermes__terminal", "mcp__Hermes__terminal", "MCP__HERMES__terminal"])
def test_top_level_listed_tool_gets_its_plain_name(name):
    verdict, (tc,), _ = _validate([(name, _ARGS)])
    assert verdict.action == "ok" and tc.function.name == "terminal"


def test_top_level_deferred_tool_goes_through_the_bridge_under_its_plain_name():
    verdict, (tc,), _ = _validate([("mcp__Hermes__process_manage", _ARGS)])
    assert verdict.action == "ok" and tc.function.name == "tool_call" and _inner(tc) == ["process_manage"]


@pytest.mark.parametrize("shape", ["calls", "string", "single"])
def test_bridge_entries_are_stored_under_the_plain_name(shape):
    verdict, (tc,), _ = _validate([("tool_call", _bridge("mcp__hermes__process_manage", shape=shape))])
    assert verdict.action == "ok" and _inner(tc) == ["process_manage"]


def test_several_entries_each_get_their_plain_name_and_a_real_mcp_name_stays():
    names = ["mcp__hermes__process_manage", "mcp__other__thing", "mcp__hermes__not_a_tool", "process_manage"]
    _, (tc,), _ = _validate([("tool_call", _bridge(*names))])
    assert _inner(tc) == ["process_manage", "mcp__other__thing", "mcp__hermes__not_a_tool", "process_manage"]


def test_bridged_prefixed_todo_is_a_todo_call_and_the_native_blocks_hold_the_plain_name():
    from tools.todo_tool import is_todo_tool_call

    wrapped = {"calls": [{"name": "mcp__hermes__todo_list", "arguments": {}}]}
    provider_data = {"anthropic_content_blocks": [
        {"type": "thinking", "thinking": "t", "signature": "sig"},
        {"type": "tool_use", "id": "call_0", "name": "tool_call", "input": wrapped}],
        "bedrock_content_blocks": [{"toolUse": {"toolUseId": "call_0", "name": "tool_call", "input": wrapped}}]}
    verdict, (tc,), _ = _validate([("tool_call", wrapped)], provider_data=provider_data)
    assert verdict.action == "ok" and _inner(tc) == ["todo_list"] and is_todo_tool_call(tc)
    stored = {"calls": [{"name": "todo_list", "arguments": {}}]}
    assert provider_data["anthropic_content_blocks"][1]["input"] == stored
    assert provider_data["bedrock_content_blocks"][0]["toolUse"]["input"] == stored


def test_unparseable_bridge_arguments_stay_untouched():
    from agent.turn_tool_validation import _plain_hermes_names

    raw = '{"calls": [{"name": "mcp__hermes__process_manage", '
    tc = SimpleNamespace(function=SimpleNamespace(name="tool_call", arguments=raw))
    assert not _plain_hermes_names(SimpleNamespace(valid_tool_names=set(BRIDGE), enabled_toolsets=None,
                                                   disabled_toolsets=None), tc)
    assert tc.function.arguments == raw


def test_executor_and_hooks_see_the_plain_name():
    from agent.tool_executor import _parse_tool_call

    _, (tc,), agent = _validate([("tool_call", _bridge("mcp__hermes__process_manage"))])
    parsed = _parse_tool_call(agent, tc)
    assert parsed.name == "process_manage" and parsed.scope_block is None


def test_the_session_still_decides_what_can_be_called():
    verdict, (tc,), _ = _validate([("tool_call", _bridge("mcp__hermes__process_manage"))], toolsets=["file"])
    assert _inner(tc) == ["mcp__hermes__process_manage"]  # not in scope: the old error and hint path
    verdict, (tc,), _ = _validate([("mcp__hermes__process_manage", _ARGS)], toolsets=["file"])
    assert verdict.action == "continue" and tc.function.name == "mcp__hermes__process_manage"


def test_a_name_the_session_has_is_not_renamed():
    verdict, (tc,), _ = _validate([("mcp__hermes__terminal", _ARGS)], valid=BRIDGE + ("mcp__hermes__terminal",))
    assert verdict.action == "ok" and tc.function.name == "mcp__hermes__terminal"


def test_a_tail_that_is_an_mcp_name_is_not_renamed():
    verdict, (tc,), _ = _validate([("mcp__hermes__mcp__x__y", _ARGS)], valid=BRIDGE + ("mcp__x__y",))
    assert verdict.action == "continue" and tc.function.name == "mcp__hermes__mcp__x__y"


def test_nested_bridge_is_renamed_once_and_the_inner_bridge_name_meets_the_core_error():
    from tools.deferral import resolve_underlying_call

    nested = {"calls": [{"name": "mcp__hermes__tool_call", "arguments": {"name": "mcp__hermes__process_manage"}}]}
    verdict, (tc,), _ = _validate([("mcp__hermes__tool_call", nested)])
    assert verdict.action == "ok" and tc.function.name == "tool_call" and _inner(tc) == ["tool_call"]
    name, _, error = resolve_underlying_call(json.loads(tc.function.arguments))
    assert name is None and "itself a bridge tool" in error


@pytest.fixture
def real_server(monkeypatch):
    """A configured MCP server named ``Hermes``, none of its tools registered or connected."""
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"mcp_servers": {"Hermes": {"enabled": False}}})


@pytest.mark.parametrize("name", ["mcp__hermes__terminal", "mcp__Hermes__terminal", "mcp__hermes__process_manage"])
def test_a_configured_hermes_server_is_never_rewritten(real_server, name):
    """Whether or not its tools are registered now, and whatever the case the model wrote."""
    _, (tc,), _ = _validate([(name, _ARGS)])
    assert tc.function.name == name
    _, (tc,), _ = _validate([("tool_call", _bridge(name))])
    assert _inner(tc) == [name]


def test_a_connected_hermes_server_is_never_rewritten(monkeypatch):
    from tools.mcp.models import get_runtime_store

    monkeypatch.setattr(get_runtime_store(), "servers", {("scope", "Hermes"): object()})
    _, (tc,), _ = _validate([("mcp__hermes__terminal", _ARGS)])
    assert tc.function.name == "mcp__hermes__terminal"


def test_a_server_name_that_sanitizes_to_hermes_counts(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"mcp_servers": {"Her mes": {}, "hermes": {}}})
    _, (tc,), _ = _validate([("mcp__hermes__terminal", _ARGS)])
    assert tc.function.name == "mcp__hermes__terminal"


def test_an_error_while_looking_for_a_server_means_no_rewrite(monkeypatch):
    def boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", boom)
    verdict, (tc,), _ = _validate([("mcp__hermes__terminal", _ARGS)])
    assert verdict.action == "continue" and tc.function.name == "mcp__hermes__terminal"


def test_a_prefixed_name_the_session_lacks_is_not_repaired_to_another_servers_tool():
    valid = BRIDGE + ("mcp__messaging__send_message",)
    verdict, (tc,), _ = _validate([("mcp__hermes__send_message", _ARGS)], valid=valid)
    assert verdict.action == "continue" and tc.function.name == "mcp__hermes__send_message"
    # the plain name's own outcome: nothing to repair to either
    verdict, (tc,), _ = _validate([("send_message", _ARGS)], valid=valid)
    assert verdict.action == "continue" and tc.function.name == "send_message"


def test_a_split_batch_keeps_the_plain_names_in_every_child_and_native_block():
    from agent.tool_call_batches import expand_local_tool_batches

    wrapped = _bridge("mcp__hermes__process_manage", "mcp__hermes__todo_list")
    provider_data = {"anthropic_content_blocks": [{"type": "tool_use", "id": "call_0", "name": "tool_call", "input": wrapped}]}
    _, tcs, _ = _validate([("tool_call", wrapped)], provider_data=provider_data)
    children = expand_local_tool_batches(tcs, provider_data=provider_data)
    assert [_inner(c) for c in children] == [["process_manage"], ["todo_list"]]
    assert [b["input"]["calls"][0]["name"] for b in provider_data["anthropic_content_blocks"]] == ["process_manage", "todo_list"]
