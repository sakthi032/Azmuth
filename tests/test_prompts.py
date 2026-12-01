"""SYSTEM_PROMPT_TEMPLATE rendering, brace-lint, and Brain smoke tests.

Any unescaped {field} in the template will fail here instead of
crashing the app on the first turn.
"""

from __future__ import annotations

import itertools
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.brain.prompts import (
    SYSTEM_PROMPT_TEMPLATE,
    _PROMPT_PLACEHOLDERS,
    _render_prompt_template,
    build_system_prompt,
)
from app.tools.base import RiskLevel, ToolMetadata


def test_format_strictly_renders():
    """The safe renderer must substitute all four placeholders cleanly."""
    rendered = _render_prompt_template(
        SYSTEM_PROMPT_TEMPLATE,
        {
            "identity_block": "IDENTITY",
            "context_block": "CONTEXT",
            "language_name": "English",
            "tool_list": "(none)",
        },
    )
    assert "IDENTITY" in rendered
    assert "CONTEXT" in rendered
    assert "English" in rendered
    assert "(none)" in rendered
    assert "{focused: true}" in rendered


def test_safe_renderer_ignores_unknown_braces():
    """Even if an unescaped {literal} is added to a prompt template,
    _render_prompt_template must never raise KeyError or ValueError."""
    rendered = _render_prompt_template(
        "Lang={language_name} json={focused: true} escaped={{ok}}",
        {
            "identity_block": "ID",
            "context_block": "CTX",
            "language_name": "English",
            "tool_list": "TOOLS",
        },
    )
    assert rendered == "Lang=English json={focused: true} escaped={ok}"


def test_build_system_prompt_all_combinations():
    """build_system_prompt() must render for every language, principal/tool
    combination, and optional block combination without unreplaced
    placeholders or KeyError."""
    from app.security.capabilities import Capability
    sample_tool = ToolMetadata(
        name="sample_tool",
        description="Sample {braces} tool",
        parameters={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
        capability=Capability.USE_BASIC_TOOLS,
        risk_level=RiskLevel.LOW,
        requires_confirmation=True,
        can_run_async=True,
    )
    languages = ["en", "ta", "ta-Latn", "fr"]
    tool_sets = [(), (sample_tool,)]
    identities = ["", "## Identity\n\nCreator mode {user: Sakthi}."]
    contexts = ["", "## Current context\n\n{\"tab\": \"youtube\"}"]

    for lang, tools, ident, ctx in itertools.product(languages, tool_sets, identities, contexts):
        prompt = build_system_prompt(
            language=lang,
            tools=tools,
            identity_block=ident,
            context_block=ctx,
        )
        for placeholder in _PROMPT_PLACEHOLDERS:
            assert f"{{{placeholder}}}" not in prompt, (
                f"Unreplaced placeholder {{{placeholder}}} for lang={lang}"
            )
        if tools:
            assert "sample_tool" in prompt
            assert "[REQUIRES CONFIRMATION]" in prompt
        else:
            assert "(None. Answer directly from your own knowledge.)" in prompt


def test_template_brace_lint():
    """Scan SYSTEM_PROMPT_TEMPLATE line by line for any { or } that is not
    a known {placeholder} or an escaped {{ / }} pair, failing with the line number."""
    known = sorted(_PROMPT_PLACEHOLDERS)
    errors: list[str] = []
    for lineno, line in enumerate(SYSTEM_PROMPT_TEMPLATE.splitlines(), start=1):
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch == "{":
                if i + 1 < n and line[i + 1] == "{":
                    i += 2
                    continue
                matched_known = False
                for name in known:
                    token = f"{{{name}}}"
                    if line.startswith(token, i):
                        i += len(token)
                        matched_known = True
                        break
                if matched_known:
                    continue
                errors.append(f"line {lineno}: unescaped '{{' in {line!r}")
                i += 1
            elif ch == "}":
                if i + 1 < n and line[i + 1] == "}":
                    i += 2
                    continue
                errors.append(f"line {lineno}: unescaped '}}' in {line!r}")
                i += 1
            else:
                i += 1

    assert not errors, "Invalid braces in SYSTEM_PROMPT_TEMPLATE:\n" + "\n".join(errors)


def test_build_system_prompt_happy_path():
    prompt = build_system_prompt(language="en", tools=())
    assert "Azmuth" in prompt
    assert "Available tools" in prompt


def test_build_system_prompt_tamil():
    prompt = build_system_prompt(language="ta", tools=())
    assert "தமிழ்" in prompt


def test_search_intent_overrides_dedicated_tools():
    """Reproduces bug 8: 'search the web for gold price news' called
    get_gold_rate instead of search_web. Prompt must carve out an
    exception when the user explicitly says search/find/news."""
    prompt = build_system_prompt(language="en", tools=())
    lower = prompt.lower()
    anchor = lower.find("prefer dedicated tools over search")
    assert anchor >= 0, "prefer-dedicated section missing"
    region = lower[anchor:anchor + 800]
    assert (
        "search" in region
        and ("exception" in region or "override" in region or "instead" in region)
    ), (
        "Prefer-dedicated-tools section must carve out an exception for "
        "explicit search/news/find requests."
    )


@pytest.mark.asyncio
async def test_brain_smoke_hi_real_prompt_builder(tmp_path):
    """End-to-end smoke test: start real Brain with a stub LLM provider and
    send 'hi' through the real pipeline (without mocking build_system_prompt)."""
    from app.brain.pipeline import Brain
    from app.config.settings import load_settings
    from app.llm.messages import ChatRequest, ChatResponse, ModelInfo
    from app.memory.backends.sqlite_backend import SqliteMemoryBackend
    from app.memory.conversation.manager import SessionManager
    from app.memory.manager import MemoryManager
    from app.security.modes import AssuranceLevel, PermissionMode, Principal
    from app.security.permissions import PermissionManager
    from app.security.workspace import ProjectWorkspacePolicy
    from app.tools.manager import ToolManager
    from app.voice.input_manager import InputSource, UserInput

    class _StubProvider:
        name = "stub"
        model = "stub"

        def __init__(self) -> None:
            self.requests: list[ChatRequest] = []

        def is_available(self) -> bool:
            return True

        async def chat(self, request: ChatRequest) -> ChatResponse:
            self.requests.append(request)
            return ChatResponse(
                content="Hello! How can I help?",
                tool_calls=(),
                model="stub",
                provider="stub",
            )

        def get_model_info(self) -> ModelInfo:
            return ModelInfo(provider="stub", model="stub", context_window=None, supports_streaming=False)

    class _Lang:
        def resolve_response_language(self, text: str, session_language: str | None = None) -> str:
            return "en"

    settings = load_settings(environ={}, create_directories=False)
    memory = MemoryManager(settings, SqliteMemoryBackend(tmp_path / "mem.db"))
    sessions = SessionManager(settings)
    perms = PermissionManager(workspace_policy=ProjectWorkspacePolicy.from_paths([]))
    tools = ToolManager(perms, event_bus=None)
    provider = _StubProvider()

    brain = Brain(
        llm=provider,
        memory=memory,
        sessions=sessions,
        language=_Lang(),
        tools=tools,
        search=None,
        event_bus=None,
        llm_router=None,
        planner=None,
    )
    principal = Principal(
        user_id="creator",
        mode=PermissionMode.CREATOR,
        assurance=AssuranceLevel.HIGH,
        methods=("pin",),
        authenticated_at=datetime.now(timezone.utc),
    )
    resp = await brain.respond(
        UserInput(text="hi", language="en", source=InputSource.TEXT),
        principal=principal,
    )
    assert resp.text == "Hello! How can I help?"
    assert len(provider.requests) == 1
    system_msg = provider.requests[0].messages[0].content
    assert "Azmuth" in system_msg
    assert "{focused: true}" in system_msg
