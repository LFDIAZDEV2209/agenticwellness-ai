"""Integración router→modelo efectivo→tools→checkpoint con modelos falsos."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, call

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agents.prompts import (
    PATIENT_SCOPE_POLICY,
    SERVICE_DELIVERY_POLICY,
    TEXT_DELIVERY_POLICY,
    VOICE_DELIVERY_POLICY,
    WHATSAPP_SCOPE_POLICY,
)
from app.agents.runtime_registry import AgentRuntimeRegistry
from app.core.config import Settings, get_settings
from app.graph.graph import build_graph
from app.vita import runtime
from app.vita.contracts import ContextEnvelope
from app.vita.routing import capability_scope
from tests.fakes import RecordingFakeModel
from tests.test_runtime_registry import AGENT_ID, VERSION_ID, make_session_with_row


@pytest.mark.parametrize(
    "text,scope",
    [
        ("Mi plan nutricional", "nutrition"),
        ("¿Qué puedo ver de mi alimentación?", "nutrition"),
        ("Show me my nutrition plan", "nutrition"),
        ("My meal plan", "nutrition"),
        ("Mi entreno de hoy", "exercise"),
        ("My training today", "exercise"),
        ("Marca mi rutina como completada", "exercise"),
        ("Complete my exercise", "exercise"),
        ("Mis tests pendientes", "assessments"),
        ("My pending assessments", "assessments"),
        ("Pon mi podcast asignado", "podcast"),
        ("Play my assigned podcast", "podcast"),
        ("¿Qué tengo para hoy?", "day"),
        ("What is my day?", "day"),
        ("Mi progreso", "progress"),
        ("Show my progress", "progress"),
        ("Mi plan nutricional para hoy", "nutrition"),
        ("Show my nutrition plan for today", "nutrition"),
        ("¿Qué tengo hoy de almuerzo?", "nutrition"),
        ("What do I have for today for lunch?", "nutrition"),
        ("Mi rutina para hoy", "exercise"),
        ("My workout for today", "exercise"),
        ("Mis podcasts para hoy", "podcast"),
        ("My podcasts for today", "podcast"),
        ("Mis tests para hoy", "assessments"),
        ("My assessments for today", "assessments"),
        ("Mi progreso para hoy", "progress"),
        ("My progress for today", "progress"),
        # Frases reales del incidente 20-11 (app/voz): «no tengo acceso a tu plan».
        ("¿Cuál es mi plan de hoy?", "nutrition"),
        ("Cuál es mi plan de hoy", "nutrition"),
        ("What should be my nutritional plan?", "nutrition"),
        ("¿Qué debo comer hoy?", "nutrition"),
        ("¿Qué como hoy?", "nutrition"),
    ],
)
def test_representative_personal_queries_have_selective_read_route(text, scope):
    assert capability_scope(text) == scope
    assert capability_scope(text, unambiguous=True) == scope


@pytest.mark.parametrize(
    "text",
    [
        "Muestra mi plan nutricional y mi progreso",
        "Show my nutrition plan and my progress",
        "Mi plan nutricional y mis tareas para hoy",
        "My nutrition plan and my tasks for today",
        "Mi plan nutricional y qué tengo para hoy",
        "My nutrition plan and what do I have for today",
        "Mi plan nutricional y un resumen del día",
        "My nutrition plan and a summary of my day",
        "Mi desayuno y mi almuerzo para hoy",
        "Show my breakfast and lunch for today",
    ],
)
def test_two_personal_scopes_do_not_claim_single_read_is_sufficient(text):
    assert capability_scope(text) == "nutrition"
    assert capability_scope(text, unambiguous=True) is None


@pytest.mark.parametrize(
    "channel,explicit,multiple",
    [
        ("text", False, False),
        ("text", True, False),
        ("voice", False, False),
        ("voice", True, False),
        ("text", True, True),
        ("whatsapp", False, False),
        ("whatsapp", True, False),
    ],
)
async def test_base_and_specialist_can_read_facts_without_erp_tool_config(
    monkeypatch, explicit, channel, multiple
):
    monkeypatch.setattr(get_settings(), "vita_voice_max_tokens", 137)
    checkpoint = MemorySaver()
    model = RecordingFakeModel(responses=[AIMessage(content="El menú vigente figura en tu plan")])
    if multiple:
        model.responses.insert(
            0,
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "get_my_nutrition", "args": {}, "id": "nutrition"},
                    {"name": "get_my_progress", "args": {}, "id": "progress"},
                ],
            ),
        )
    model_options = []

    def factory(**options):
        model_options.append(options)
        return model

    registry = AgentRuntimeRegistry(model_factory=factory, checkpointer_factory=lambda: checkpoint)
    monkeypatch.setattr(runtime, "runtime_registry", registry)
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
                    "routing": {"keywords": [], "topics": [], "channels": ["text", "voice"]},
                }
            ]
        ),
    )
    facts = AsyncMock(return_value=ContextEnvelope(status="ok", data={"menu": "vigente"}))
    monkeypatch.setattr("app.tools.vita.read_context", facts)

    @asynccontextmanager
    async def unlocked(_):
        yield

    monkeypatch.setattr("app.vita.locking.thread_guard", unlocked)
    base = build_graph(model=model, checkpointer=checkpoint)
    config = {"configurable": {"thread_id": "owner::thread", "user_id": "owner"}}
    config["configurable"]["message_channel"] = channel
    text = "Mi plan nutricional y mi progreso" if multiple else "Mi plan nutricional"
    turn = await runtime.resolve_turn(
        user_id="owner",
        text=text,
        session=make_session_with_row(
            {
                "provider": "openai",
                "model": "specialist-effective",
                "max_tokens": 333,
                "tools": [],
            }
        ),
        base_graph=base,
        config=config,
        explicit=AGENT_ID if explicit else None,
        channel=channel,
    )
    result = await turn.graph.ainvoke({"input": text, "agent": turn.agent_id}, config=config)
    if multiple:
        facts.assert_has_awaits(
            [call("nutrition", "owner"), call("progress", "owner")], any_order=True
        )
        assert facts.await_count == 2
        assert set(result["tools_used"]) == {"get_my_nutrition", "get_my_progress"}
    else:
        facts.assert_awaited_once_with("nutrition", "owner")
        assert result["tools_used"] == ["get_my_nutrition"]
    if explicit:
        assert turn.agent_id == AGENT_ID and turn.version_id == VERSION_ID
        if channel == "voice":
            # El primer modelo es el agente compilado; el overlay de voz
            # recompila con el modelo rápido.
            assert model_options[-1]["model"] == get_settings().vita_voice_model
            assert all(o["model"] == "specialist-effective" for o in model_options[:-1])
            assert [o["max_tokens"] for o in model_options] == [333, 137]
        else:
            assert all(o["model"] == "specialist-effective" for o in model_options)
            assert all(o["max_tokens"] == 333 for o in model_options)
        assert all(o["provider"] == "openai" for o in model_options)
    elif channel == "voice":
        assert [o["max_tokens"] for o in model_options] == [137]
    else:
        assert all("max_tokens" not in o for o in model_options)
    assert len(model.prompts) == (2 if multiple else 1)
    assert "vigente" in str(model.prompts[-1])
    scope_policy = WHATSAPP_SCOPE_POLICY if channel == "whatsapp" else PATIENT_SCOPE_POLICY
    assert all(p[0].content == scope_policy for p in model.prompts)
    for prompt in model.prompts:
        policies = [message.content for message in prompt if message.type == "system"]
        assert policies.count(VOICE_DELIVERY_POLICY) == (1 if channel == "voice" else 0)
    if channel == "voice":
        assert "no markdown" in VOICE_DELIVERY_POLICY
        assert "at most one useful question" in VOICE_DELIVERY_POLICY
        assert "Do not impersonate a human" in VOICE_DELIVERY_POLICY
        assert "source title" in VOICE_DELIVERY_POLICY


def test_voice_model_token_limit_leaves_room_for_reasoning_and_tools(monkeypatch):
    monkeypatch.delenv("VITA_VOICE_MAX_TOKENS", raising=False)
    assert Settings(_env_file=None).vita_voice_max_tokens == 1024


@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
async def test_classifier_provider_failure_falls_back(monkeypatch, failure):
    def broken(**_):
        raise failure("provider failed")

    monkeypatch.setattr(runtime, "get_chat_model", broken)
    from tests.test_vita_routing import agent

    assert await runtime.classify("Consulta ambigua", [agent("new", "new", [])]) is None


@pytest.mark.parametrize("channel", ["text", "voice"])
@pytest.mark.parametrize(
    "text,expected",
    [
        ("¿Qué puedes hacer?", True),
        ("How can you help me?", True),
        ("Según el protocolo de psicología, ¿qué puedes hacer para la ansiedad?", False),
    ],
)
async def test_brief_service_delivery_does_not_reduce_documentary_answers(channel, text, expected):
    model = RecordingFakeModel(responses=[AIMessage(content="Respuesta sintética")])
    graph = build_graph(model=model, tools=[], checkpointer=MemorySaver())
    await graph.ainvoke(
        {"input": text},
        config={
            "configurable": {
                "thread_id": "service",
                "message_channel": channel,
                "vita_history": {"revision": 1},
                "language": "es",
            }
        },
    )
    policies = [m.content for m in model.prompts[0] if m.type == "system"]
    assert (SERVICE_DELIVERY_POLICY in policies) is expected
    assert policies[0] == PATIENT_SCOPE_POLICY
    assert (VOICE_DELIVERY_POLICY in policies) is (channel == "voice")
    assert (TEXT_DELIVERY_POLICY in policies) is (channel == "text")


@pytest.mark.parametrize("recorded", [False, True])
async def test_task_completion_is_read_only_and_backend_status_is_the_only_evidence(
    monkeypatch, recorded
):
    text = (
        "Consta completada en el programa"
        if recorded
        else "Está pendiente; abre la rutina para confirmar"
    )
    model = RecordingFakeModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "get_my_exercise", "args": {}, "id": "task"}]
            ),
            AIMessage(content=text),
        ]
    )
    facts = AsyncMock(
        return_value=ContextEnvelope(
            status="ok",
            data={"taskStatus": "completed" if recorded else "pending"},
        )
    )
    monkeypatch.setattr("app.tools.vita.read_context", facts)
    from app.tools.registry import TOOLS_BY_NAME

    graph = build_graph(
        model=model, tools=[TOOLS_BY_NAME["get_my_exercise"]], checkpointer=MemorySaver()
    )
    result = await graph.ainvoke(
        {"input": "Marca mi rutina como completada"},
        config={
            "configurable": {"thread_id": f"read-{recorded}", "user_id": "owner"},
        },
    )
    assert result["tools_used"] == ["get_my_exercise"]
    assert result["messages"][-1].content == text
    assert (
        "Never claim a task was completed or XP awarded without a canonical backend result"
        in model.prompts[0][0].content
    )
    assert "Reading, opening or listening never completes" in model.prompts[1][0].content
