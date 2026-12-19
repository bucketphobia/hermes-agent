"""A parked MCP server gets one reconnect at the start of a turn once its connect cooldown lapsed,
instead of waiting for the parked self-probe (backoff up to an hour)."""

import threading
import time
from types import SimpleNamespace

import pytest

from tools.mcp import manager as disc
from tools.mcp.models import get_runtime_store

store = get_runtime_store()


def _server(**kw):
    base = dict(session=None, _park_reason="connect failed", _park_quiet=False, _auth_park=None,
                _reconnect_event=threading.Event())
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def parked(monkeypatch):
    srv = _server()
    monkeypatch.setattr(disc, "_enabled_config_names", lambda: {"alpha"})
    monkeypatch.setattr(disc, "_PARKED_WAKE_WAIT_SEC", 0.0)
    monkeypatch.setitem(store.servers, "alpha", srv)
    yield srv
    disc._clear_connect_failure("alpha")


def test_wakes_after_cooldown_and_stamps_the_next_one(parked):
    disc._record_connect_failure("alpha")
    assert disc.retry_parked_mcp_servers() == []  # still cooling down
    assert not parked._reconnect_event.is_set()

    store.connect_retry_after[disc._server_key("alpha")] = time.monotonic() - 1
    assert disc.retry_parked_mcp_servers() == ["alpha"]
    assert parked._reconnect_event.is_set()
    assert disc._connect_cooldown_active("alpha")  # next wake waits out a longer cooldown
    assert store.connect_failures[disc._server_key("alpha")] == 2

    parked._reconnect_event.clear()
    assert disc.retry_parked_mcp_servers() == []
    assert not parked._reconnect_event.is_set()


@pytest.mark.parametrize("change", [
    {"_park_quiet": True},
    {"_auth_park": (object(), 1)},
    {"_header_auth_park": "rejected"},
    {"_in_connect_attempt": True},
    {"_park_reason": "permanent: endpoint gone"},
    {"_park_reason": None},
])
def test_leaves_parks_that_need_a_person(parked, change):
    for key, value in change.items():
        setattr(parked, key, value)
    assert disc.retry_parked_mcp_servers() == []
    assert not parked._reconnect_event.is_set()


def test_a_live_server_clears_its_cooldown_state(parked):
    disc._record_connect_failure("alpha")
    parked.session, parked._park_reason = object(), None
    assert disc.retry_parked_mcp_servers() == []
    assert not disc._connect_cooldown_active("alpha")
    assert disc._server_key("alpha") not in store.connect_failures


def test_turn_start_refresh_retries_parked_servers(monkeypatch):
    from agent import turn_context

    calls = []
    monkeypatch.setattr(disc, "retry_parked_mcp_servers", lambda: calls.append("retry"))
    monkeypatch.setattr(disc, "has_registered_mcp_tools", lambda: False)
    turn_context._refresh_mcp_tools_between_turns(SimpleNamespace(_skip_mcp_refresh=False))
    assert calls == ["retry"]


def test_a_failing_retry_does_not_skip_the_tool_refresh(monkeypatch):
    from agent import turn_context
    from agent import tool_snapshot

    def boom():
        raise RuntimeError("config unreadable")

    refreshed = []
    monkeypatch.setattr(disc, "retry_parked_mcp_servers", boom)
    monkeypatch.setattr(disc, "has_registered_mcp_tools", lambda: True)
    monkeypatch.setattr(tool_snapshot, "refresh_agent_mcp_tools", lambda agent, **kw: refreshed.append(agent))
    agent = SimpleNamespace(_skip_mcp_refresh=False)
    turn_context._refresh_mcp_tools_between_turns(agent)
    assert refreshed == [agent]


def test_nothing_parked_returns_before_reading_config(monkeypatch):
    def no_config():
        raise AssertionError("config read")

    monkeypatch.setattr(disc, "_enabled_config_names", no_config)
    monkeypatch.setitem(store.servers, "alpha", _server(session=object(), _park_reason=None))
    assert disc.retry_parked_mcp_servers() == []


def test_does_not_wake_a_server_with_an_open_circuit(parked, monkeypatch):
    monkeypatch.setattr(disc, "_check_circuit_breaker", lambda name: "open")
    assert disc.retry_parked_mcp_servers() == []
    assert not parked._reconnect_event.is_set()


def test_only_wakes_the_current_profile(monkeypatch):
    from tools.mcp import models

    current = _server()
    other = _server()
    monkeypatch.setattr(models, "_mcp_registry_scope", lambda: "profile-a")
    monkeypatch.setattr(disc, "_enabled_config_names", lambda: {"alpha"})
    monkeypatch.setattr(disc, "_PARKED_WAKE_WAIT_SEC", 0.0)
    monkeypatch.setitem(store.servers, models._server_key("alpha", "profile-a", current=False), current)
    monkeypatch.setitem(store.servers, models._server_key("alpha", "profile-b", current=False), other)
    try:
        assert disc.retry_parked_mcp_servers() == ["alpha"]
        assert current._reconnect_event.is_set()
        assert not other._reconnect_event.is_set()
    finally:
        disc._clear_connect_failure("alpha")
