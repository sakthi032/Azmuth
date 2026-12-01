
"""Browser tab tools backed by the extension bridge.

One tool set per installed Chromium browser. Each tool wraps one
extension action. The extension uses the real chrome.tabs API, so
these cover actions CDP does not expose: pin, mute, group, close
without the debug port.
"""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from app.automation.chrome_extension_bridge import get_bridge
from app.security.capabilities import Capability
from app.tools.base import RiskLevel, Tool


# --------------------------------------------------------------------------
# Base
# --------------------------------------------------------------------------
class _ExtToolBase(Tool):
    name: ClassVar[str] = "ext_tool"
    description: ClassVar[str] = "Browser extension tool"
    action: ClassVar[str] = ""
    browser: ClassVar[str] = "chrome"

    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    capability: ClassVar[Capability] = Capability.ADVANCED_AUTOMATION
    risk_level: ClassVar[RiskLevel] = RiskLevel.MEDIUM
    requires_confirmation: ClassVar[bool] = False
    can_run_async: ClassVar[bool] = True

    def is_available(self) -> bool:
        try:
            return get_bridge().is_available(self.browser)
        except Exception:
            return False

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        bridge = get_bridge()
        result = await asyncio.to_thread(
            bridge.send_command, self.browser, self.action, kwargs
        )
        return {"browser": self.browser, **result}


_TAB_ID_PARAM = {
    "type": "object",
    "properties": {"tab_id": {"type": "integer"}},
    "required": ["tab_id"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------
# Concrete tools
# --------------------------------------------------------------------------
class BrowserExtListTabsTool(_ExtToolBase):
    action = "list"
    capability = Capability.VIEW_SYSTEM_STATUS
    risk_level = RiskLevel.LOW
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object", "properties": {}, "additionalProperties": False,
    }


class BrowserExtCloseTabTool(_ExtToolBase):
    action = "close"
    risk_level = RiskLevel.HIGH
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtCloseMatchingTool(_ExtToolBase):
    action = "close_matching"
    risk_level = RiskLevel.HIGH
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "match": {"type": "string", "minLength": 1, "maxLength": 200},
            "query": {"type": "string", "minLength": 1, "maxLength": 200},
            "tab_id": {"type": "integer"},
            "confirmed": {"type": "boolean"},
        },
        "required": [],
        "additionalProperties": False,
    }

    async def execute(
        self,
        *,
        match: str | None = None,
        query: str | None = None,
        tab_id: int | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        from app.core.errors import AutomationError

        bridge = get_bridge()
        listing = await asyncio.to_thread(
            bridge.send_command, self.browser, "list", {},
        )
        tabs = listing.get("tabs") or []
        query_val = (match if match is not None else query) or ""

        if tab_id is not None:
            target = next((t for t in tabs if t.get("id") == tab_id), None)
            if target is None:
                raise AutomationError(f"no {self.browser} tab with id {tab_id}")
        else:
            if not query_val:
                raise AutomationError("match/query or tab_id is required")
            needle = query_val.lower()
            hits = [
                t for t in tabs
                if needle in (t.get("title") or "").lower()
                or needle in (t.get("url") or "").lower()
            ]
            if not hits:
                raise AutomationError(
                    f"no {self.browser} tab matched {query_val!r}. "
                    f"Open tabs: {[(t.get('title') or '')[:60] for t in tabs[:10]]}"
                )
            if len(hits) > 1:
                candidates = [
                    {
                        "id": t["id"],
                        "title": t.get("title", ""),
                        "url": t.get("url", ""),
                        "active": bool(t.get("active", False)),
                    }
                    for t in hits
                ]
                numbered = "\n".join(
                    f"{i}. {c['title'] or c['url']}"
                    for i, c in enumerate(candidates, 1)
                )
                return {
                    "status": "ambiguous",
                    "browser": self.browser,
                    "closed": 0,
                    "ambiguous": True,
                    "candidates": candidates,
                    "matches": [
                        {
                            "tab_id": c["id"],
                            "title": c["title"],
                            "url": c["url"],
                        }
                        for c in candidates
                    ],
                    "numbered_list": numbered,
                    "message": (
                        f"{len(hits)} {self.browser} tabs match {query_val!r}:\n"
                        f"{numbered}\n"
                        "Ask the user which one to close (e.g. '1', '2', or 'both'), "
                        f"then call {self.browser}_ext_close_tab with the chosen tab_id."
                    ),
                }
            target = hits[0]

        if target.get("active") and not confirmed:
            return {
                "status": "requires_confirm",
                "browser": self.browser,
                "closed": 0,
                "requires_confirm": True,
                "active_tab": {
                    "tab_id": target["id"],
                    "id": target["id"],
                    "title": target.get("title", ""),
                    "url": target.get("url", ""),
                    "active": True,
                },
                "message": (
                    "The only matching tab is the active tab in its window. "
                    "It may hold unsaved form input. Ask the user to "
                    "confirm before closing, then call "
                    f"{self.browser}_ext_close_tab with tab_id="
                    f"{target['id']}."
                ),
            }

        await asyncio.to_thread(
            bridge.send_command,
            self.browser,
            "close",
            {"tab_id": target["id"]},
        )
        after = await asyncio.to_thread(
            bridge.send_command, self.browser, "list", {},
        )
        remaining_tabs = after.get("tabs") or []
        verified = all(t.get("id") != target["id"] for t in remaining_tabs)
        return {
            "status": "closed",
            "browser": self.browser,
            "closed": 1,
            "ambiguous": False,
            "closed_tab": {
                "id": target["id"],
                "title": target.get("title", ""),
                "url": target.get("url", ""),
            },
            "closed_tabs": [target.get("title", "")],
            "remaining_count": len(remaining_tabs),
            "verified": verified,
        }


class BrowserExtOpenTabTool(_ExtToolBase):
    action = "open"
    capability = Capability.OPEN_APPLICATION
    risk_level = RiskLevel.LOW
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "minLength": 1, "maxLength": 2048},
            "active": {"type": "boolean"},
            "focus_existing": {
                "type": "boolean",
                "description": (
                    "Default true. When true, if any tab is already "
                    "open on the same host as `url`, that tab is "
                    "focused (and the browser window brought to front) "
                    "instead of opening a new one. Set to false ONLY "
                    "when the user explicitly says 'open a NEW tab' or "
                    "'open in a new window'."
                ),
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    }

    async def execute(
        self,
        *,
        url: str,
        active: bool = True,
        focus_existing: bool = True,
    ) -> dict[str, Any]:
        bridge = get_bridge()

        if focus_existing:
            from urllib.parse import urlparse
            host = (urlparse(url).hostname or "").lower()
            if host:
                try:
                    listing = await asyncio.to_thread(
                        bridge.send_command, self.browser, "list", {},
                    )
                    tabs = listing.get("tabs") or []
                    match = next(
                        (
                            t for t in tabs
                            if host in (t.get("url") or "").lower()
                        ),
                        None,
                    )
                    if match and match.get("id") is not None:
                        act = await asyncio.to_thread(
                            bridge.send_command,
                            self.browser,
                            "activate",
                            {"tab_id": match["id"]},
                        )
                        return {
                            "browser": self.browser,
                            "focused": True,
                            "created": False,
                            "tab_id": match["id"],
                            "title": match.get("title", ""),
                            "url": match.get("url", ""),
                            **(act or {}),
                        }
                except Exception:
                    # Non-fatal: fall through to create-new
                    pass

        result = await asyncio.to_thread(
            bridge.send_command,
            self.browser,
            "open",
            {"url": url, "active": active},
        )
        return {"browser": self.browser, "focused": False, "created": True, **result}

class BrowserExtActivateTabTool(_ExtToolBase):
    action = "activate"
    risk_level = RiskLevel.LOW
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtNavigateTabTool(_ExtToolBase):
    action = "navigate"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "tab_id": {"type": "integer"},
            "url": {"type": "string", "minLength": 1, "maxLength": 2048},
        },
        "required": ["tab_id", "url"],
        "additionalProperties": False,
    }


class BrowserExtReloadTabTool(_ExtToolBase):
    action = "reload"
    risk_level = RiskLevel.LOW
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "tab_id": {"type": "integer"},
            "bypass_cache": {"type": "boolean"},
        },
        "required": ["tab_id"],
        "additionalProperties": False,
    }


class BrowserExtPinTabTool(_ExtToolBase):
    action = "pin"
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtUnpinTabTool(_ExtToolBase):
    action = "unpin"
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtMuteTabTool(_ExtToolBase):
    action = "mute"
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtUnmuteTabTool(_ExtToolBase):
    action = "unmute"
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtDuplicateTabTool(_ExtToolBase):
    action = "duplicate"
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtDiscardTabTool(_ExtToolBase):
    action = "discard"
    risk_level = RiskLevel.LOW
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtGroupTabTool(_ExtToolBase):
    action = "group"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "tab_id": {"type": "integer"},
            "title": {"type": "string", "maxLength": 64},
        },
        "required": ["tab_id"],
        "additionalProperties": False,
    }


class BrowserExtUngroupTabTool(_ExtToolBase):
    action = "ungroup"
    parameters: ClassVar[dict[str, Any]] = _TAB_ID_PARAM


class BrowserExtMoveTabTool(_ExtToolBase):
    action = "move"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "tab_id": {"type": "integer"},
            "index": {"type": "integer", "minimum": -1},
            "window_id": {"type": "integer"},
        },
        "required": ["tab_id", "index"],
        "additionalProperties": False,
    }


class BrowserExtEvalJsTool(_ExtToolBase):
    action = "eval_js"
    capability = Capability.ADVANCED_AUTOMATION
    risk_level = RiskLevel.HIGH
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "tab_id": {"type": "integer"},
            "javascript": {"type": "string", "minLength": 1, "maxLength": 4000},
        },
        "required": ["tab_id", "javascript"],
        "additionalProperties": False,
    }


class BrowserExtClickOnPageTool(_ExtToolBase):
    action = "click_on_page"
    capability = Capability.ADVANCED_AUTOMATION
    risk_level = RiskLevel.HIGH
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "tab_id": {"type": "integer"},
            "text": {"type": "string", "minLength": 1, "maxLength": 200},
        },
        "required": ["tab_id", "text"],
        "additionalProperties": False,
    }

# --------------------------------------------------------------------------
# Name + description table
# --------------------------------------------------------------------------
_SPECS: dict[type[_ExtToolBase], tuple[str, str]] = {
    BrowserExtListTabsTool: (
        "ext_list_tabs",
        "List every tab in {display} with numeric id, pinned, muted, "
        "active flags. Uses the real tabs API, not CDP.",
    ),
    BrowserExtCloseTabTool: (
        "ext_close_tab",
        "Close a single {display} tab by its numeric tab id.",
    ),
    BrowserExtCloseMatchingTool: (
        "ext_close_matching",
        "Close a single {display} tab whose title or URL contains the "
        "given substring (case-insensitive). Behaviour: "
        "(1) exactly one match and it is NOT the active tab → close "
        "it, response {closed: 1}; "
        "(2) multiple matches → returns {ambiguous: true, matches: "
        "[{tab_id, title, url}, ...]} WITHOUT closing anything — list "
        "the matches and ask the user which specific tab to close, "
        "then call ext_close_tab with the chosen tab_id; "
        "(3) exactly one match but it IS the active tab → returns "
        "{requires_confirm: true, active_tab} WITHOUT closing — ask "
        "the user to confirm, then call ext_close_tab. "
        "Never close the active tab silently: it may have unsaved "
        "form input.",
    ),
    BrowserExtOpenTabTool: (
        "ext_open_tab",
        "Open a URL in {display}. By default (focus_existing=true) "
        "this focuses an existing tab on the same host — it does NOT "
        "open a new tab if the site is already open. Set "
        "focus_existing=false ONLY when the user explicitly says "
        "'open a NEW tab' or 'open in a new window'. Response shape: "
        "{focused: true, tab_id, title, url} when it reused an "
        "existing tab, {created: true, tab_id, title, url} when it "
        "opened a new one.",
    ),
    BrowserExtActivateTabTool: (
        "ext_activate_tab",
        "Bring a {display} tab to the front (switch to it) by numeric id. "
        "Also focuses the browser window.",
    ),
    BrowserExtNavigateTabTool: (
        "ext_navigate_tab",
        "Navigate an existing {display} tab to a URL by numeric id. "
        "Does NOT open a new tab.",
    ),
    BrowserExtReloadTabTool: (
        "ext_reload_tab",
        "Reload a {display} tab by numeric id.",
    ),
    BrowserExtPinTabTool: (
        "ext_pin_tab",
        "Pin a {display} tab by numeric id.",
    ),
    BrowserExtUnpinTabTool: (
        "ext_unpin_tab",
        "Unpin a {display} tab by numeric id.",
    ),
    BrowserExtMuteTabTool: (
        "ext_mute_tab",
        "Mute a {display} tab by numeric id.",
    ),
    BrowserExtUnmuteTabTool: (
        "ext_unmute_tab",
        "Unmute a {display} tab by numeric id.",
    ),
    BrowserExtDuplicateTabTool: (
        "ext_duplicate_tab",
        "Duplicate a {display} tab by numeric id.",
    ),
    BrowserExtDiscardTabTool: (
        "ext_discard_tab",
        "Discard (suspend) a {display} tab to free memory. The tab stays "
        "in the strip and reloads when clicked.",
    ),
    BrowserExtGroupTabTool: (
        "ext_group_tab",
        "Add a {display} tab to a new tab group with an optional title.",
    ),
    BrowserExtUngroupTabTool: (
        "ext_ungroup_tab",
        "Remove a {display} tab from its group.",
    ),
    BrowserExtMoveTabTool: (
        "ext_move_tab",
        "Move a {display} tab to a different index or window.",
    ),

    BrowserExtEvalJsTool: (
        "ext_eval_js",
        "Run JavaScript in a {display} tab and return the value. The "
        "expression is evaluated in the page context. Use for reading "
        "DOM, finding links, inspecting state.",
    ),
    BrowserExtClickOnPageTool: (
        "ext_click_on_page",
        "Click an element on a {display} page by its visible text. "
        "Finds the first visible element whose text contains the given "
        "string and clicks it.",
    ),
}


def build_extension_tools(browser_names: tuple[str, ...]) -> tuple[Tool, ...]:
    """Build a tool set for every named browser.

    Called with ``installed_profiles()`` names — chrome, edge, brave,
    opera, vivaldi. Each browser gets one tool per action, named
    ``<browser>_ext_<action>``.
    """
    tools: list[Tool] = []
    for browser in browser_names:
        display = browser.capitalize()
        for cls, (suffix, desc) in _SPECS.items():
            instance = cls()
            object.__setattr__(instance, "browser", browser)
            object.__setattr__(instance, "name", f"{browser}_{suffix}")
            object.__setattr__(
                instance, "description", desc.replace("{display}", display)
            )
            tools.append(instance)
    return tuple(tools)


__all__ = ["build_extension_tools"]
