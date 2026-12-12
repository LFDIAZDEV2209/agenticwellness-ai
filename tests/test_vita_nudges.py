from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage

from app.api.routes import nudges


def facts(**changes):
    data = dict(
        user_id=uuid4(),
        screen="home",
        language="es",
        hour=16,
        day=41,
        streak=0,
        closed=False,
        steps=[],
        meals=["des"],
        water_ml=250,
        water_target_ml=2750,
        has_menu=True,
        has_exercise=True,
        doses=0,
        symptoms=False,
    )
    return nudges.Signals(**(data | changes))


@pytest.mark.parametrize(
    ("topic", "text", "updates"),
    [
        ("silent", "", {}),
        ("menu", "¿Vemos el menú?", {"has_menu": False}),
        ("water", "¿Registramos agua?", {"water_ml": 2750}),
        ("exercise", "¿Nos movemos?", {"steps": ["exercise"]}),
        ("voice", "Dosis de 50 mg", {}),
        ("menu", "¿Vemos tu menú de 1500 kcal?", {}),
        ("menu", "Toma una pastilla.", {}),
        ("checkin", "¿Cerramos el día?", {"closed": True}),
        ("celebrate", "¡Muy bien!", {}),
        ("voice", "¿Hablamos?", {"symptoms": True}),
    ],
)
def test_silence(topic, text, updates):
    assert not nudges.deliver(facts(**updates), nudges.Invitation(topic=topic, message=text))


async def test_nudge_uses_only_owner_topic_and_structured_signals(monkeypatch):
    data = facts()
    model = MagicMock()
    invoke = AsyncMock(return_value=nudges.Invitation(topic="menu", message="¿Repasamos el menú?"))
    model.with_structured_output.return_value.ainvoke = invoke
    monkeypatch.setattr(nudges, "get_chat_model", lambda **kw: model)
    graph = AsyncMock()
    graph.aget_state.return_value = SimpleNamespace(
        values={"messages": [HumanMessage(content="Mi ejercicio de hoy. Referencia PRIVADA")]}
    )
    assert (await nudges.nudge(data, graph))["action"] == {
        "type": "navigate",
        "destination": "wellness-diet",
    }
    assert str(data.user_id) in str(graph.aget_state.await_args)
    assert "PRIVADA" not in str(invoke.await_args) and str(data.user_id) not in str(
        invoke.await_args
    )
    invoke.side_effect = TimeoutError
    assert await nudges.nudge(data, graph) == {}


@pytest.mark.parametrize("screen", ["home", "wellness-diet", "exercise", "protocol", "profile"])
def test_shell_modules_after_gateway_mapping(screen):
    assert facts(screen=screen).screen == screen


@pytest.mark.parametrize(
    ("last", "topic"),
    [
        ("¿Qué tengo en mi desayuno?", "menu"),
        ("What is my workout today?", "exercise"),
        ("¿Qué me falta hoy?", "checkin"),
        ("¿Cómo va mi progreso?", "celebrate"),
    ],
)
async def test_previous_topic_is_suppressed_even_if_model_repeats_it(monkeypatch, last, topic):
    graph = AsyncMock()
    graph.aget_state.return_value = SimpleNamespace(
        values={"messages": [HumanMessage(content=last)]}
    )
    model = MagicMock()
    draft = nudges.Invitation(topic=topic, message="¿Lo vemos?")
    model.with_structured_output.return_value.ainvoke = AsyncMock(return_value=draft)
    monkeypatch.setattr(nudges, "get_chat_model", lambda **kw: model)
    data = facts(steps=["diet"])
    assert nudges.deliver(data, draft)
    assert await nudges.nudge(data, graph) == {}
    model.with_structured_output.return_value.ainvoke.assert_awaited_once()
