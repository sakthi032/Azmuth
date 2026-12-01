"""Browser tab rules — open/focus/close with a mocked bridge."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.core.errors import AutomationError
from app.tools.builtin.chrome_extension_tools import (
    BrowserExtCloseMatchingTool,
    BrowserExtOpenTabTool,
)


def _bridge_with(responses: dict[str, dict]):
    bridge = MagicMock()

    def send_command(browser, action, params):
        resp = responses.get(action)
        if resp is None:
            return {"ok": True}
        return resp

    bridge.send_command = send_command
    bridge.is_available = lambda _b=None: True
    return bridge


@pytest.mark.asyncio
async def test_open_focuses_existing_youtube():
    bridge = _bridge_with({
        "list": {"tabs": [
            {"id": 42, "title": "YouTube", "url": "https://www.youtube.com/"},
            {"id": 43, "title": "Google", "url": "https://google.com/"},
        ]},
        "activate": {"ok": True, "title": "YouTube", "url": "https://www.youtube.com/"},
    })
    with patch(
        "app.tools.builtin.chrome_extension_tools.get_bridge",
        return_value=bridge,
    ):
        tool = BrowserExtOpenTabTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(url="https://youtube.com")

    assert result["focused"] is True
    assert result["created"] is False
    assert result["tab_id"] == 42


@pytest.mark.asyncio
async def test_open_creates_when_no_existing():
    bridge = _bridge_with({
        "list": {"tabs": [
            {"id": 43, "title": "Google", "url": "https://google.com/"},
        ]},
        "open": {"ok": True, "tab_id": 99, "title": "YouTube", "url": "https://youtube.com"},
    })
    with patch(
        "app.tools.builtin.chrome_extension_tools.get_bridge",
        return_value=bridge,
    ):
        tool = BrowserExtOpenTabTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(url="https://youtube.com")

    assert result["created"] is True
    assert result["focused"] is False
    assert result["tab_id"] == 99


@pytest.mark.asyncio
async def test_open_force_new_always_creates():
    bridge = _bridge_with({
        "list": {"tabs": [
            {"id": 42, "title": "YouTube", "url": "https://www.youtube.com/"},
        ]},
        "open": {"ok": True, "tab_id": 100, "title": "YouTube", "url": "https://youtube.com"},
    })
    with patch(
        "app.tools.builtin.chrome_extension_tools.get_bridge",
        return_value=bridge,
    ):
        tool = BrowserExtOpenTabTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(url="https://youtube.com", focus_existing=False)

    assert result["created"] is True
    assert result["focused"] is False
    assert result["tab_id"] == 100


@pytest.mark.asyncio
async def test_close_single_match_closes():
    bridge = _bridge_with({
        "list": {"tabs": [
            {"id": 42, "title": "YouTube - Video 1", "url": "https://www.youtube.com/watch?v=1", "active": False},
            {"id": 43, "title": "Google", "url": "https://google.com/", "active": True},
        ]},
        "close": {"ok": True, "closed": 1},
    })
    with patch(
        "app.tools.builtin.chrome_extension_tools.get_bridge",
        return_value=bridge,
    ):
        tool = BrowserExtCloseMatchingTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(match="YouTube")

    assert result["closed"] == 1
    assert result["ambiguous"] is False


@pytest.mark.asyncio
async def test_close_multiple_returns_ambiguous():
    bridge = _bridge_with({
        "list": {"tabs": [
            {"id": 42, "title": "YouTube - Video 1", "url": "https://www.youtube.com/watch?v=1", "active": False},
            {"id": 44, "title": "YouTube - Video 2", "url": "https://www.youtube.com/watch?v=2", "active": False},
        ]},
    })
    with patch(
        "app.tools.builtin.chrome_extension_tools.get_bridge",
        return_value=bridge,
    ):
        tool = BrowserExtCloseMatchingTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(match="YouTube")

    assert result["ambiguous"] is True
    assert result["closed"] == 0
    assert len(result["matches"]) == 2


@pytest.mark.asyncio
async def test_close_active_tab_requires_confirm():
    bridge = _bridge_with({
        "list": {"tabs": [
            {"id": 42, "title": "YouTube - Video 1", "url": "https://www.youtube.com/watch?v=1", "active": True},
        ]},
    })
    with patch(
        "app.tools.builtin.chrome_extension_tools.get_bridge",
        return_value=bridge,
    ):
        tool = BrowserExtCloseMatchingTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(match="YouTube")

    assert result["requires_confirm"] is True
    assert result["closed"] == 0
    assert result["active_tab"]["tab_id"] == 42


@pytest.mark.asyncio
async def test_close_no_match_raises():
    bridge = _bridge_with({
        "list": {"tabs": [
            {"id": 43, "title": "Google", "url": "https://google.com/"},
        ]},
    })
    with patch(
        "app.tools.builtin.chrome_extension_tools.get_bridge",
        return_value=bridge,
    ):
        tool = BrowserExtCloseMatchingTool()
        object.__setattr__(tool, "browser", "chrome")
        with pytest.raises(AutomationError, match="no chrome tab matched"):
            await tool.execute(match="YouTube")


@pytest.mark.asyncio
async def test_close_matching_two_youtube_tabs_returns_status_ambiguous_and_candidates():
    """Enforce in code: >1 matching tab returns status='ambiguous' + candidates
    with {id, title, url, active} and never closes any tab."""
    closed_calls = []
    bridge = MagicMock()

    def send_command(browser, action, params):
        if action == "list":
            return {"tabs": [
                {"id": 42, "title": "YouTube - Home", "url": "https://www.youtube.com/", "active": True},
                {"id": 44, "title": "YouTube - Music", "url": "https://www.youtube.com/watch?v=abc", "active": False},
            ]}
        if action == "close":
            closed_calls.append(params)
            return {"ok": True}
        return {"ok": True}

    bridge.send_command = send_command
    bridge.is_available = lambda _b=None: True

    with patch("app.tools.builtin.chrome_extension_tools.get_bridge", return_value=bridge):
        tool = BrowserExtCloseMatchingTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(query="youtube")

    assert result["status"] == "ambiguous"
    assert result["closed"] == 0
    assert closed_calls == []
    assert result["candidates"] == [
        {"id": 42, "title": "YouTube - Home", "url": "https://www.youtube.com/", "active": True},
        {"id": 44, "title": "YouTube - Music", "url": "https://www.youtube.com/watch?v=abc", "active": False},
    ]
    assert "1. YouTube - Home" in result["message"]
    assert "2. YouTube - Music" in result["message"]


@pytest.mark.asyncio
async def test_close_matching_single_verifies_by_listing_remaining_tabs():
    """Closing 1 tab must verify by listing remaining tabs and return title, url, remaining_count."""
    tabs = [
        {"id": 42, "title": "YouTube - Video 1", "url": "https://www.youtube.com/watch?v=1", "active": False},
        {"id": 43, "title": "Google", "url": "https://google.com/", "active": True},
    ]
    bridge = MagicMock()

    def send_command(browser, action, params):
        if action == "list":
            return {"tabs": list(tabs)}
        if action == "close":
            tabs[:] = [t for t in tabs if t["id"] != params["tab_id"]]
            return {"ok": True}
        return {"ok": True}

    bridge.send_command = send_command
    bridge.is_available = lambda _b=None: True

    with patch("app.tools.builtin.chrome_extension_tools.get_bridge", return_value=bridge):
        tool = BrowserExtCloseMatchingTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(match="youtube")

    assert result["status"] == "closed"
    assert result["closed"] == 1
    assert result["closed_tab"] == {
        "id": 42,
        "title": "YouTube - Video 1",
        "url": "https://www.youtube.com/watch?v=1",
    }
    assert result["remaining_count"] == 1
    assert result["verified"] is True


@pytest.mark.asyncio
async def test_close_matching_with_tab_id_closes_specific_tab():
    """Passing tab_id closes only that tab even when multiple tabs match query."""
    tabs = [
        {"id": 42, "title": "YouTube - Home", "url": "https://www.youtube.com/", "active": False},
        {"id": 44, "title": "YouTube - Music", "url": "https://www.youtube.com/watch?v=abc", "active": False},
    ]
    bridge = MagicMock()

    def send_command(browser, action, params):
        if action == "list":
            return {"tabs": list(tabs)}
        if action == "close":
            tabs[:] = [t for t in tabs if t["id"] != params["tab_id"]]
            return {"ok": True}
        return {"ok": True}

    bridge.send_command = send_command
    bridge.is_available = lambda _b=None: True

    with patch("app.tools.builtin.chrome_extension_tools.get_bridge", return_value=bridge):
        tool = BrowserExtCloseMatchingTool()
        object.__setattr__(tool, "browser", "chrome")
        result = await tool.execute(query="youtube", tab_id=44)

    assert result["status"] == "closed"
    assert result["closed_tab"]["id"] == 44
    assert result["remaining_count"] == 1
    assert [t["id"] for t in tabs] == [42]