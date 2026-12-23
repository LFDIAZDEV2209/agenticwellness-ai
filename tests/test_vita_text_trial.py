"""Prueba controlada del modelo y el estilo del chat de texto (apagada por defecto)."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agents.prompts import TEXT_DELIVERY_POLICY, TEXT_STYLE_ADDENDUM
from app.agents.runtime_registry import AgentRuntimeRegistry
from app.core.config import Settings, get_settings
from app.graph.graph import build_graph
from app.vita import runtime
from app.vita.contracts import ContextEnvelope
from tests.fakes import RecordingFakeModel
from tests.test_runtime_registry import AGENT_ID, VERSION_ID, make_session_with_row


def test_trial_is_off_by_default(monkeypatch):
    monkeypatch.delenv("VITA_TEXT_MODEL", raising=False)
    monkeypatch.delenv("VITA_TEXT_STYLE_ADDENDUM", raising=False)
    s = Settings(_env_file=None)
    assert s.vita_text_model == "" and s.vita_text_style_addendum is False


def test_addendum_matches_the_variant_that_was_measured():
    from evals.chat_model.run import VARIANTS

    assert TEXT_STYLE_ADDENDUM.strip() == VARIANTS["tweak3"].strip()


async def _run_text_turn(monkeypatch, *, model_name, addendum):
    settings = get_settings()
    monkeypatch.setattr(settings, "vita_text_model", model_name)
    monkeypatch.setattr(settings, "vita_text_style_addendum", addendum)
    checkpoint = MemorySaver()
    model = RecordingFakeModel(responses=[AIMessage(content="Tu menú vigente es este")])
    options = []

    def factory(**kw):
        options.append(kw)
        return model

    monkeypatch.setattr(
        runtime,
        "runtime_registry",
        AgentRuntimeRegistry(model_factory=factory, checkpointer_factory=lambda: checkpoint),
    )
    monkeypatch.setattr(runtime, "get_chat_model", factory)
    monkeypatch.setattr(
        runtime,
        "read_catalog",
        AsyncMock(
            return_value=[
                {
                    "id": AGENT_ID,
                    "runtimeKey": AGENT_ID,
                    "slug": "new-specialist",
                    "name": "Nuevo",
                    "versionId": VERSION_ID,
                    "versionNumber": 1,
                    "routing": {"keywords": [], "topics": [], "channels": ["text"]},
                }
            ]
        ),
    )
    monkeypatch.setattr(
        "app.tools.vita.read_context",
        AsyncMock(return_value=ContextEnvelope(status="ok", data={"menu": "vigente"})),
    )

    @asynccontextmanager
    async def unlocked(_):
        yield

    monkeypatch.setattr("app.vita.locking.thread_guard", unlocked)
    monkeypatch.setattr("app.vita.locking.wait_thread_guard", unlocked)
    monkeypatch.setattr(
        "app.history.service.history_service.before_turn_locked", AsyncMock(return_value=None)
    )
    config = {
        "configurable": {
            "thread_id": "owner::thread",
            "vita_history": {"user_id": "owner", "thread_id": "thread", "revision": 1},
            "user_id": "owner",
            "message_channel": "text",
        }
    }
    turn = await runtime.resolve_turn(
        user_id="owner",
        text="Mi plan nutricional",
        session=make_session_with_row(
            {
                "provider": "openai",
                "model": "specialist-effective",
                "max_tokens": 333,
                "tools": [],
            }
        ),
        base_graph=build_graph(model=model, checkpointer=checkpoint),
        config=config,
        explicit=AGENT_ID,
        channel="text",
    )
    await turn.graph.ainvoke(
        {"input": "Mi plan nutricional", "agent": turn.agent_id}, config=config
    )
    systems = "\n".join(m.content for p in model.prompts for m in p if m.type == "system")
    return options, systems


async def test_trial_off_keeps_agent_model_and_prompt(monkeypatch):
    options, systems = await _run_text_turn(monkeypatch, model_name="", addendum=False)
    assert all(o["model"] == "specialist-effective" for o in options)
    assert TEXT_DELIVERY_POLICY in systems and TEXT_STYLE_ADDENDUM not in systems


async def test_trial_on_swaps_model_and_adds_addendum(monkeypatch):
    options, systems = await _run_text_turn(
        monkeypatch, model_name="claude-haiku-5-5", addendum=True
    )
    last = options[-1]
    assert last["model"] == "claude-haiku-5-5" and last["provider"] == "anthropic"
    assert last["max_tokens"] == get_settings().vita_text_min_max_tokens
    assert "temperature" not in last
    assert TEXT_STYLE_ADDENDUM in systems and TEXT_DELIVERY_POLICY in systems


@pytest.mark.parametrize("addendum", [False, True])
async def test_addendum_is_independent_of_the_model_switch(monkeypatch, addendum):
    options, systems = await _run_text_turn(monkeypatch, model_name="", addendum=addendum)
    assert all(o["model"] == "specialist-effective" for o in options)
    assert (TEXT_STYLE_ADDENDUM in systems) is addendum
