"""Item 4: routing tier upgrade + limited-mode detection."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.brain.pipeline import Brain
from app.config.settings import load_settings
from app.llm.messages import ToolDefinition
from app.llm.registry import ModelPurpose, ModelRegistry, ModelSpec
from app.llm.router import LLMRouter


def _make_brain():
    return Brain(
        llm=MagicMock(),
        memory=MagicMock(),
        sessions=MagicMock(),
        language=MagicMock(),
        tools=None,
        search=None,
        planner=MagicMock(),
    )


def test_resolve_purpose_upgrades_fast_to_chat_for_tools():
    brain = _make_brain()
    td = ToolDefinition(name="x", description="y", parameters={"type": "object"})
    effective, reason = brain._resolve_purpose_and_reason(
        ModelPurpose.FAST, (td,), "default"
    )
    assert effective == ModelPurpose.CHAT
    assert reason == "has_tools"


def test_resolve_purpose_keeps_chat_when_no_tools():
    brain = _make_brain()
    effective, reason = brain._resolve_purpose_and_reason(
        ModelPurpose.CHAT, (), "default"
    )
    assert effective == ModelPurpose.CHAT
    assert reason == "default"


def test_resolve_purpose_preserves_vision_reason():
    brain = _make_brain()
    td = ToolDefinition(name="x", description="y", parameters={"type": "object"})
    effective, reason = brain._resolve_purpose_and_reason(
        ModelPurpose.FAST, (td,), "vision"
    )
    assert effective == ModelPurpose.CHAT
    assert reason == "vision"


class _FakeProvider:
    name = "fake"
    def __init__(self, **_kw):
        pass
    def is_available(self):
        return True


def _router_with(specs: list[ModelSpec]) -> LLMRouter:
    registry = ModelRegistry()
    for s in specs:
        registry.register(s)
    return LLMRouter(
        load_settings(environ={}, create_directories=False),
        registry,
        provider_classes={"fake": _FakeProvider},
    )


def test_router_not_degraded_when_tier1_available():
    router = _router_with([
        ModelSpec(
            name="best", provider="fake",
            purposes=frozenset({ModelPurpose.CHAT}),
            tier=1, is_local=False,
        ),
    ])
    assert router.is_degraded(ModelPurpose.CHAT) is False


def test_router_is_degraded_when_only_lightweight_available():
    router = _router_with([
        ModelSpec(
            name="cheap", provider="fake",
            purposes=frozenset({ModelPurpose.CHAT}),
            tier=3, is_local=False,
        ),
    ])
    assert router.is_degraded(ModelPurpose.CHAT) is True


def test_router_not_degraded_when_nothing_available():
    """Zero models available is 'offline', not 'degraded'."""
    router = _router_with([
        ModelSpec(
            name="cheap", provider="fake",
            purposes=frozenset({ModelPurpose.CHAT}),
            tier=3, is_local=False,
        ),
    ])
    # Mark the only model unhealthy
    spec = router.registry.by_purpose(ModelPurpose.CHAT)[0]
    router.record_failure(spec, cooldown_seconds=60)
    assert router.is_degraded(ModelPurpose.CHAT) is False


@pytest.mark.asyncio
async def test_tool_calling_turn_skips_nemotron_lightning_for_reasoning(caplog):
    """Tool-calling turns must never fall back to tier-3 nemotron-3.5-lightning
    when a REASONING tier-1/2 model is available, and must log the reason."""
    import logging
    from app.llm.messages import ChatResponse, Message, Role

    called_models: list[str] = []

    class _TrackingProvider:
        def __init__(self, model: str = "", **_kw):
            self.model = model
            self.name = "nvidia_nim"

        def is_available(self):
            return True

        async def chat(self, _req):
            called_models.append(self.model)
            return ChatResponse(
                content="ok", tool_calls=(), model=self.model, provider="nvidia_nim",
            )

    registry = ModelRegistry()
    chat_t1 = ModelSpec(
        name="minimaxai/minimax-m3.1-flash", provider="nvidia_nim",
        purposes=frozenset({ModelPurpose.CHAT}), tier=1, is_local=False,
    )
    lightning = ModelSpec(
        name="nvidia/nemotron-3.5-lightning-30b-a3b", provider="nvidia_nim",
        purposes=frozenset({ModelPurpose.CHAT, ModelPurpose.FAST}), tier=3, is_local=False,
    )
    ultra = ModelSpec(
        name="nvidia/nemotron-3-ultra-550b-a55b", provider="nvidia_nim",
        purposes=frozenset({ModelPurpose.REASONING}), tier=1, is_local=False,
    )
    for s in (chat_t1, lightning, ultra):
        registry.register(s)

    router = LLMRouter(
        load_settings(environ={}, create_directories=False),
        registry,
        provider_classes={"nvidia_nim": _TrackingProvider},
    )
    router.record_failure(chat_t1, cooldown_seconds=60)

    brain = Brain(
        llm=MagicMock(),
        memory=MagicMock(),
        sessions=MagicMock(),
        language=MagicMock(),
        tools=None,
        search=None,
        llm_router=router,
        planner=MagicMock(),
    )
    td = ToolDefinition(name="chrome_ext_close_matching", description="close", parameters={"type": "object"})
    with caplog.at_level(logging.INFO, logger="azmuth.brain.pipeline"):
        resp = await brain._chat_with_fallback(
            ModelPurpose.FAST,
            (Message(Role.USER, "ippo youtube tab a close pannu"),),
            tools=(td,),
            routing_reason="has_tools",
        )

    assert resp.model == "nvidia/nemotron-3-ultra-550b-a55b"
    assert "nvidia/nemotron-3.5-lightning-30b-a3b" not in called_models
    assert any("routing turn" in r.message and getattr(r, "reason", None) == "has_tools" for r in caplog.records)