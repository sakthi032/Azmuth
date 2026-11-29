"""Item 3: per-turn timing + first-token timeout failover."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.brain.pipeline import Brain
from app.core.errors import ProviderUnavailableError
from app.llm.messages import ChatResponse
from app.llm.registry import ModelPurpose
from app.voice.input_manager import InputSource, UserInput


def _make_brain(providers):
    """providers: dict[name -> provider stub]"""
    specs = []
    for name in providers:
        spec = MagicMock()
        spec.name = name
        specs.append(spec)

    router = MagicMock()
    router.registry.by_purpose.return_value = specs
    router.for_model.side_effect = lambda name: providers[name]
    router.record_success = MagicMock()
    router.record_failure = MagicMock()

    tools = MagicMock()
    tools.list_metadata = MagicMock(return_value=())
    tools.metadata = MagicMock(return_value=None)
    tools.invoke = AsyncMock()

    memory = MagicMock()
    memory.recall_hybrid = MagicMock(return_value=[])
    memory.recall = MagicMock(return_value=[])

    sessions = MagicMock()
    session = MagicMock()
    session.id = "s1"
    session.language = "en"
    session.add_user_message = MagicMock()
    session.add_assistant_message = MagicMock()
    sessions.get_or_create = MagicMock(return_value=session)

    language = MagicMock()
    language.resolve_response_language = MagicMock(return_value="en")

    return Brain(
        llm=MagicMock(),
        memory=memory, sessions=sessions, language=language,
        tools=tools, search=None, event_bus=None,
        llm_router=router, planner=MagicMock(),
    )


@pytest.mark.asyncio
async def test_first_token_timeout_fails_over():
    """A provider that stalls past first-token timeout must fail over
    to the next healthy candidate."""
    async def stalling_stream(_req):
        await asyncio.sleep(60)
        yield  # never reached

    stalling = MagicMock()
    stalling.name = "slow"
    stalling.model = "slow-model"
    stalling.stream = stalling_stream
    stalling.chat = AsyncMock(side_effect=RuntimeError("unreachable"))

    async def fast_stream(_req):
        class Chunk:
            text = "hello"
            delta = "hello"
            tool_calls = ()
        yield Chunk()

    fast = MagicMock()
    fast.name = "fast"
    fast.model = "fast-model"
    fast.stream = fast_stream
    fast.chat = AsyncMock(return_value=ChatResponse(
        content="hello", tool_calls=(), model="fast-model",
        provider="fast",
    ))

    brain = _make_brain({"slow": stalling, "fast": fast})
    # Patch first_token_timeout so the test doesn't wait 20 s
    brain._first_token_timeout = 0.5

    async def _on_delta(_): return None
    resp = await brain._chat_stream_with_fallback(
        ModelPurpose.CHAT,
        messages=(),
        tools=(),
        on_delta=_on_delta,
        routing_reason="test",
    )
    assert "hello" in (resp.content or "")
    brain._llm_router.record_failure.assert_called_with(
        brain._llm_router.registry.by_purpose.return_value[0]
    )


@pytest.mark.asyncio
async def test_turn_timing_logged(caplog):
    """respond() must emit TURN_TIMING with per-phase breakdown."""
    import logging
    caplog.set_level(logging.INFO, logger="brain.pipeline")

    brain = _make_brain({
        "stub": MagicMock(
            name="stub", model="stub",
            stream=AsyncMock(),
            chat=AsyncMock(return_value=ChatResponse(
                content="ok", tool_calls=(), model="stub",
                provider="stub",
            )),
        ),
    })
    ui = UserInput(text="hi", language="en", source=InputSource.TEXT)
    await brain.respond(ui)

    timing_records = [
        r for r in caplog.records
        if getattr(r, "event", "") == "TURN_TIMING"
    ]
    assert timing_records, (
        f"expected TURN_TIMING log record; got: "
        f"{[(getattr(r,'event',None), r.getMessage()) for r in caplog.records]}"
    )
    rec = timing_records[0]
    timing = getattr(rec, "timing", None)
    assert isinstance(timing, dict), (
        f"expected timing dict, got: {type(timing)}"
    )
    assert "total_ms" in timing