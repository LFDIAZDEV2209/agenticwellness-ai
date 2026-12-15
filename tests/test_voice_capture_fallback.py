"""Un registro pedido por voz no pierde la orden cuando el planificador falla.

Llamada real en dev (15-12-2026): «registra mi peso» → el plan falló → el modelo general
preguntó el peso sin marcar la aclaración → «75 kilos» llegó sin la orden y Vita repitió
«¿Qué medida, valor y unidad registro?» hasta improvisar que no sabía si había guardado.
"""

import asyncio
import logging
from unittest.mock import AsyncMock, Mock

import pytest

from app.api.routes import vita_voice
from app.core.config import get_settings
from app.graph import nodes
from app.tools.policy import spec_for
from app.voice import client_ui
from app.voice.order import Operation, Sequence
from tests.test_vita_voice import body, post, rig  # noqa: F401

UI = [{"type": "function", "function": {"name": "vita_ui"}}]
MEASUREMENT = ("¿Qué medida, valor y unidad registro?", "What measurement, value and unit?")


def failing_plan(monkeypatch, exc):
    plan = AsyncMock(side_effect=exc)
    monkeypatch.setattr(client_ui, "plan_order", plan)
    return plan


@pytest.mark.parametrize(
    "text,english,question",
    [
        ("Vita registra mi peso", False, MEASUREMENT[0]),
        ("Vita, log my weight", True, MEASUREMENT[1]),
        ("Registra mi pulso", False, MEASUREMENT[0]),
        ("Registra agua", False, "¿Cuánta agua tomaste, en vasos o mililitros?"),
        ("Log my mood", True, "How is your mood, from 1 to 5?"),
    ],
)
@pytest.mark.parametrize(
    "exc", [ValueError("missing_value"), ValueError("truncated_plan"), TimeoutError()]
)
async def test_failed_plan_for_a_capture_asks_with_the_server_marker(
    text, english, question, exc, monkeypatch
):
    failing_plan(monkeypatch, exc)
    reply = {}
    assert await client_ui.choose(text, "home", [], reply=reply, english=english) is None
    assert reply == {"text": question, "clarification": True}


async def test_failed_answer_to_a_pending_capture_asks_again(monkeypatch):
    failing_plan(monkeypatch, ValueError("mixed_decision"))
    reply = {}
    screen = {"screen": "home", "pendingOrder": "Vita registra mi peso"}
    assert await client_ui.choose("75 kilos", screen, [], reply=reply) is None
    assert reply == {"text": MEASUREMENT[0], "clarification": True}


@pytest.mark.parametrize(
    "text", ["Llévame a mi plan", "Registra mi peso y mi ánimo", "¿Cuánto pesé ayer?"]
)
async def test_failed_plan_without_one_clear_capture_keeps_the_old_path(text, monkeypatch):
    failing_plan(monkeypatch, ValueError("missing_value"))
    reply = {}
    assert await client_ui.choose(text, "home", [], reply=reply) is None
    assert reply == {}


async def test_log_names_the_planner_code_but_never_the_order(monkeypatch, caplog):
    failing_plan(monkeypatch, ValueError("missing_value"))
    with caplog.at_level(logging.INFO):
        await client_ui.choose("Vita registra mi peso secreto", "home", [], reply={})
    assert "vita_ui_choice_invalid reason=missing_value" in caplog.text
    assert "vita_ui_capture_fallback field=record_measurement" in caplog.text
    assert "secreto" not in caplog.text


async def test_unknown_error_text_is_not_logged(monkeypatch, caplog):
    failing_plan(monkeypatch, ValueError("mi peso es 75"))
    with caplog.at_level(logging.WARNING):
        await client_ui.choose("Registra mi peso", "home", [], reply={})
    assert "vita_ui_choice_invalid reason=ValueError" in caplog.text
    assert "75" not in caplog.text


async def test_value_after_the_marked_question_completes_the_weight(monkeypatch):
    model = Mock()
    result = Sequence(steps=[Operation(op="record_measurement", value="75")])
    model.with_structured_output.return_value.ainvoke = AsyncMock(return_value=result)
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **_: model)
    screen = {"screen": "home", "pendingOrder": "Vita registra mi peso"}
    decision = await client_ui.plan_order("75 kilos", screen, [])
    assert decision["plan"] == [("capture", "record_measurement")]
    assert decision["tools"] == {
        "record_measurement": {"value": 75, "metric_code": "weight", "unit_code": "kg"}
    }


async def test_failed_plan_is_a_server_clarification_over_http(rig):  # noqa: F811
    settings = get_settings()
    rig.store.record.version_id = "fixture"
    rig.monkeypatch.setattr(settings, "vita_elevenlabs_version_id", "fixture")
    rig.monkeypatch.setattr(settings, "vita_pilot_enabled", True)
    rig.monkeypatch.setattr(
        vita_voice, "pilot_context", AsyncMock(return_value={"screen": "home", "revision": 2})
    )
    publish = AsyncMock()
    rig.monkeypatch.setattr(vita_voice, "pilot_exchange", publish)
    failing_plan(rig.monkeypatch, ValueError("missing_value"))
    response = await post(rig, body("Vita registra mi peso", tools=UI))
    assert response.status_code == 200
    configurable = rig.resolver.await_args.kwargs["config"]["configurable"]
    assert configurable["vita_ui_reply"] == MEASUREMENT[0]
    assert configurable["vita_clarification"] is True
    publish.assert_not_awaited()


async def test_confirm_capture_keeps_its_own_deadline_under_the_default_cap(monkeypatch):
    """Escritura lenta (> 3 s) dentro de su plazo: no se corta como tool_timeout."""
    from langchain_core.messages import AIMessage, ToolMessage

    call = {"name": "confirm_capture", "args": {"confirmed": True}, "id": "c1"}

    class SlowNode:
        async def ainvoke(self, _state):
            await asyncio.sleep(3.3)
            return {
                "messages": [ToolMessage(content="{}", name="confirm_capture", tool_call_id="c1")]
            }

    state = {"messages": [AIMessage(content="", tool_calls=[call])]}
    assert spec_for("confirm_capture").deadline_seconds > 3.3
    message, timed_out = await nodes._run_call_with_policy(SlowNode(), state, call, 3)
    assert not timed_out and message.tool_call_id == "c1"


async def test_other_capture_tools_keep_the_default_cap():
    from langchain_core.messages import AIMessage

    call = {"name": "record_measurement", "args": {}, "id": "m1"}

    class SlowNode:
        async def ainvoke(self, _state):
            await asyncio.sleep(3.3)

    state = {"messages": [AIMessage(content="", tool_calls=[call])]}
    message, timed_out = await nodes._run_call_with_policy(SlowNode(), state, call, 3)
    assert timed_out and '"tool_timeout"' in message.content
