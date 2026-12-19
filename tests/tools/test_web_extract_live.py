"""web_extract ``live``: passed to the provider only when true, never served from or written to the extract cache."""

import asyncio

import pytest

from tools import web_result_cache as wrc
from tools import web_tools_extract as wte
from tools.web_tools import WEB_EXTRACT_SCHEMA

URL = "https://shop.example/p"


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache" / "web"
    cache_dir.mkdir(parents=True)
    monkeypatch.setattr(wrc, "_cache_dir", lambda: cache_dir)
    monkeypatch.setattr(wrc, "_web_config", dict)
    monkeypatch.setattr("tools.web_tools_extract._extract_timeout_seconds", lambda: 0)


class _Provider:
    name = "live-test"

    def __init__(self):
        self.calls = []

    async def extract(self, urls, **kwargs):
        self.calls.append(kwargs)
        return [{"url": urls[0], "title": "T", "content": f"page {len(self.calls)}", "raw_content": f"page {len(self.calls)}"}]


class _NoKwargsProvider(_Provider):
    async def extract(self, urls, format=None):
        self.calls.append({"format": format})
        return [{"url": urls[0], "title": "T", "content": "page", "raw_content": "page"}]


def _read(provider, live):
    return asyncio.run(wte._extract_safe_urls(provider, [URL], None, **({"live": True} if live else {})))[0]["content"]


def test_schema_has_an_optional_boolean_live():
    assert WEB_EXTRACT_SCHEMA["parameters"]["properties"]["live"]["type"] == "boolean"
    assert "live" not in WEB_EXTRACT_SCHEMA["parameters"]["required"]


def test_live_reaches_the_provider_only_when_true():
    provider = _Provider()
    _read(provider, live=False)
    assert provider.calls == [{"format": None}]
    provider = _Provider()
    _read(provider, live=True)
    assert provider.calls == [{"format": None, "live": True}]


def test_live_read_skips_the_cache_and_does_not_write_it():
    provider = _Provider()
    assert _read(provider, live=True) == "page 1"
    assert _read(provider, live=True) == "page 2"  # no entry was written, so no hit
    assert _read(provider, live=False) == "page 3"  # the live reads left nothing for a normal read
    assert _read(provider, live=True) == "page 4"  # a cached normal read is not served to a live read
    assert _read(provider, live=False) == "page 3"  # and the normal entry is still there


def test_provider_without_kwargs_is_read_normally_when_live():
    provider = _NoKwargsProvider()
    assert _read(provider, live=True) == "page"
    assert provider.calls == [{"format": None}]


@pytest.mark.parametrize("value, expected", [(True, True), ("true", False), (1, False), (None, False)])
def test_registered_handler_counts_only_a_real_boolean_true(monkeypatch, value, expected):
    from tools import web_tools
    from tools.registry import registry
    seen = {}

    async def fake(urls, format=None, char_limit=None, live=False):
        seen["live"] = live
        return "{}"

    monkeypatch.setattr(web_tools, "web_extract_tool", fake)
    registry.dispatch("web_extract", {"urls": [URL], "live": value})
    assert seen["live"] is expected
