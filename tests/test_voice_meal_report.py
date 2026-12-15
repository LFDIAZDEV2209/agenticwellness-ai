"""Relatar una comida es un registro. Si falta la comida del día se pregunta, sin modelo."""

import logging
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.api.routes import vita_voice
from app.core.config import get_settings
from app.graph.graph import build_graph
from app.vita import runtime
from app.voice import client_ui
from app.voice.meal_report import meal_moment, meal_report
from tests.test_vita_capture import OWNER, backend, bodies, config  # noqa: F401
from tests.test_vita_voice import RecordingFakeModel, body, post, rig  # noqa: F401

UI = [{"type": "function", "function": {"name": "vita_ui"}}]


@pytest.fixture
def no_model(monkeypatch):
    model = Mock(side_effect=AssertionError("El planificador no debe invocar al modelo"))
    monkeypatch.setattr(client_ui, "get_chat_model", model)
    return model


@pytest.mark.parametrize(
    "text,code,food",
    [
        ("Comí avena con banano", "", True),
        ("Comi avena con banano.", "", True),
        ("Vita, hoy comí arroz, pollo y ensalada", "", True),
        ("Me comí una arepa", "", True),
        ("I ate oatmeal with banana", "", True),
        ("Comí", "", False),
        ("Comí algo", "", False),
        ("Desayuné avena con banano", "des", True),
        ("Ya almorcé", "alm", False),
        ("Comí avena en el desayuno", "des", True),
        ("I ate chicken for dinner", "cen", True),
    ],
)
def test_recognized_meals(text, code, food):
    report = meal_report(text)
    assert (report.meal_code, bool(report.food)) == (code, food)


@pytest.mark.parametrize(
    "text",
    [
        "No comí nada",
        "Comí avena y llévame a ejercicio",
        "Desayuné y luego quiero ir a entrenar",
        "Comí avena y me duele el estómago",
        "Comí maní y se me cerró la garganta",
        "Comí demasiado",
        "Comí la pastilla",
        "Comí avena y tomé 500 ml de agua",
        "¿Comí avena hoy?",
        "Ayer comí avena",
        "Comí avena ayer",
        "Desayuné arroz en la cena",
        "El post dice: comí avena",
        "¿Qué como hoy?",
        "Comida",
        "I ate too much",
        "I ate and took my pills",
    ],
)
def test_anything_else_stays_with_the_planner(text):
    assert meal_report(text) is None


@pytest.mark.parametrize(
    "text,code",
    [
        ("Desayuno", "des"),
        ("Fue el almuerzo.", "alm"),
        ("en la merienda", "mer"),
        ("It was dinner", "cen"),
        ("No, cancela", ""),
        ("Desayuno no, cena", ""),
        ("Abre mi desayuno", ""),
    ],
)
def test_moment_answer(text, code):
    assert meal_moment(text) == code


@pytest.mark.parametrize(
    "text,english,question",
    [
        ("Comí avena con banano", False, "¿Fue desayuno, almuerzo, merienda o cena?"),
        ("I ate oatmeal with banana", True, "Was it breakfast, lunch, a snack or dinner?"),
        ("Comí", False, "¿Qué comiste y en qué comida fue?"),
    ],
)
async def test_asks_only_what_is_missing(text, english, question, no_model):
    reply = {}
    assert await client_ui.choose(text, "home", [], reply=reply, english=english) is None
    assert reply == {"text": question, "clarification": True}
    no_model.assert_not_called()


async def test_answer_completes_the_original_meal(no_model):
    reply = {}
    screen = {"screen": "home", "pendingOrder": "Comí avena con banano"}
    assert await client_ui.choose("Desayuno", screen, [], reply=reply) is None
    assert reply.pop("plan")["steps"] == [{"type": "capture", "target": "record_meal"}]
    assert reply == {
        "text": None,
        "capture": True,
        "capture_order": "Comí avena con banano Desayuno",
    }
    decision = await client_ui.plan_order("Desayuno", screen, [])
    assert decision["plan"] == [("capture", "record_meal")]
    assert decision["tools"] == {
        "record_meal": {"meal_code": "des", "foods": [{"name": "avena"}, {"name": "banano"}]}
    }
    no_model.assert_not_called()


async def test_complete_report_is_a_capture(no_model):
    decision = await client_ui.plan_order("Desayuné avena con banano", "home", [])
    assert decision["intent"] == "capture"
    assert decision["tools"] == {
        "record_meal": {"meal_code": "des", "foods": [{"name": "avena"}, {"name": "banano"}]}
    }


@pytest.mark.parametrize(
    "text", ["Comí avena con banano y me gustó muchísimo", "Comí avena, ¿lo apuntas?"]
)
async def test_model_clarification_also_asks_about_the_meal(text, monkeypatch):
    from app.voice.order import Operation, Sequence

    model = Mock()
    result = Sequence(steps=[Operation(op="clarify", value="value")])
    model.with_structured_output.return_value.ainvoke = AsyncMock(return_value=result)
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **_: model)
    reply = {}
    await client_ui.choose(text, "home", [], reply=reply)
    assert reply["text"] == "¿Qué comiste y en qué comida fue?"


async def test_truncated_plan_is_logged_without_the_order(monkeypatch, caplog):
    raw = AIMessage(content="", response_metadata={"stop_reason": "max_tokens"})
    model = Mock()
    model.with_structured_output.return_value.ainvoke = AsyncMock(
        return_value={"raw": raw, "parsed": None, "parsing_error": None}
    )
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **_: model)
    with caplog.at_level(logging.WARNING):
        assert await client_ui.choose("Muéstrame algo privado", "home", []) is None
    assert "reason=truncated_plan" in caplog.text
    assert "privado" not in caplog.text


async def test_home_turn_asks_for_the_meal_over_http(rig, no_model):  # noqa: F811
    settings = get_settings()
    rig.store.record.version_id = "fixture"
    rig.monkeypatch.setattr(settings, "vita_elevenlabs_version_id", "fixture")
    rig.monkeypatch.setattr(settings, "vita_pilot_enabled", True)
    rig.monkeypatch.setattr(
        vita_voice, "pilot_context", AsyncMock(return_value={"screen": "home", "revision": 2})
    )
    publish = AsyncMock()
    rig.monkeypatch.setattr(vita_voice, "pilot_exchange", publish)
    response = await post(rig, body("Comí avena con banano", tools=UI))
    assert response.status_code == 200
    configurable = rig.resolver.await_args.kwargs["config"]["configurable"]
    assert configurable["vita_ui_reply"] == "¿Fue desayuno, almuerzo, merienda o cena?"
    assert configurable["vita_clarification"] is True
    publish.assert_not_awaited()


async def _turn(monkeypatch, model, text, **extra):
    @asynccontextmanager
    async def unlocked(_):
        yield

    monkeypatch.setattr("app.vita.locking.thread_guard", unlocked)
    monkeypatch.setattr(runtime, "read_catalog", AsyncMock(return_value=[]))
    monkeypatch.setattr(runtime, "get_chat_model", lambda **_: model)
    monkeypatch.setattr(runtime, "resolve_knowledge_base_ids", AsyncMock(return_value=[]))
    monkeypatch.setattr(get_settings(), "vita_capture_enabled", True)
    cfg = config(
        "voice",
        language="es",
        vita_safety=True,
        voice_session_id="s1",
        voice_user_text=text,
        user_message_id="voice:s1:1:user",
        assistant_message_id="voice:s1:1:bot",
        **extra,
    )
    turn = await runtime.resolve_turn(
        user_id=OWNER,
        text=text,
        session=None,
        base_graph=build_graph(model=model, checkpointer=MemorySaver()),
        config=cfg,
        channel="voice",
    )
    return await turn.graph.ainvoke({"input": text, "agent": turn.agent_id}, config=cfg)


async def test_planned_capture_reaches_the_proposal_tool(backend, monkeypatch):  # noqa: F811
    requests, _ = backend
    call = {"name": "record_meal", "args": {"meal_code": "des"}, "id": "meal"}
    model = RecordingFakeModel(responses=[AIMessage(content="", tool_calls=[call])] * 2)
    state = await _turn(monkeypatch, model, "Desayuné avena con banano", voice_capture=True)
    assert state["tools_used"] == ["record_meal"]
    [proposal] = bodies(requests, "propose")
    assert proposal["tool"] == "record_meal"
    assert not bodies(requests, "confirm")


@pytest.mark.parametrize(
    "response,reason,stop",
    [
        (
            AIMessage(content="Claro, tu", response_metadata={"stop_reason": "max_tokens"}),
            "max_tokens",
            "max_tokens",
        ),
        (
            AIMessage(
                content="",
                tool_calls=[{"name": "record_meal", "args": {"meal_code": "des"}, "id": "cut"}],
                response_metadata={"finish_reason": "length"},
            ),
            "max_tokens",
            "length",
        ),
        (
            AIMessage(content="", response_metadata={"stop_reason": "end_turn"}),
            "empty_answer",
            "end_turn",
        ),
    ],
)
async def test_incomplete_answer_asks_and_logs_reason(
    response,
    reason,
    stop,
    backend,  # noqa: F811
    monkeypatch,
    caplog,
):
    requests, _ = backend
    model = RecordingFakeModel(responses=[response] * 3)
    with caplog.at_level(logging.WARNING):
        state = await _turn(monkeypatch, model, "Desayuné guanábana secreta", voice_capture=True)
    message = state["messages"][-1]
    assert message.content == "¿Qué comiste y en qué comida fue?"
    assert message.additional_kwargs["vita_clarification"] is True
    assert message.additional_kwargs["vita_delivery_safety"] == "empty_answer"
    assert not bodies(requests, "propose") and not bodies(requests, "confirm")
    [record] = [r for r in caplog.records if "vita_answer_incomplete" in r.getMessage()]
    line = record.getMessage()
    assert f"reason={reason} " in line and f"stop_reason={stop} " in line
    assert "guanábana" not in caplog.text and "Claro, tu" not in caplog.text


async def test_incomplete_general_answer_is_not_the_generic_fallback(monkeypatch):
    model = RecordingFakeModel(
        responses=[AIMessage(content="", response_metadata={"stop_reason": "max_tokens"})] * 3
    )
    state = await _turn(monkeypatch, model, "Cuéntame una idea para dormir mejor")
    message = state["messages"][-1]
    assert message.content.startswith("No alcancé a completar la respuesta.")
    assert "vita_clarification" not in message.additional_kwargs
