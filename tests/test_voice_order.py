from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.voice import client_ui
from app.voice.order import Order, Step, validated


def decision(*ops):
    return Order(steps=[Step(op=op, ref="", value=value) for op, value in ops])


def test_compound():
    result = validated(decision(("record_water", "500"), ("wellness-exercise", "")), "", {})
    assert result["tools"] == {"record_water": {"amount_ml": 500}}
    assert result["plan"] == [("capture", "record_water"), ("navigate", "wellness-exercise")]
    assert result["intent"] == "compound"
    with pytest.raises(ValueError):
        validated(decision(("external", "")), "", {})
    with pytest.raises(ValidationError):
        Step.model_validate({"op": "tap", "ref": "a", "value": "", "extra": True})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Um, let me think. Change my emergency contact", "edit_contact"),
        ("Edit the emergency contact", "edit_contact"),
        ("Cambia mi contacto de emergencia", "edit_contact"),
        ("Actualizar el contacto de emergencia", "edit_contact"),
        ("Link my WhatsApp", "pair"),
        ("Vincula mi WhatsApp", "pair"),
        ("Pair my watch", "pair"),
        ("Empareja mi reloj", "pair"),
        ("Vincula mi pulsera", "pair"),
        ("Connect my Apple Watch", "pair"),
        ("Reserva una cita", "appointment"),
        ("Book an appointment", "appointment"),
        ("Cambia mi cita", "reschedule"),
        ("Reschedule my appointment", "reschedule"),
        ("Cancela la reserva", "cancel_appointment"),
        ("Cancel my appointment", "cancel_appointment"),
        ("Vita, reprograma mi próxima cita para el lunes", "reschedule"),
        ("Show my day and cancel my booking", "cancel_appointment"),
    ],
)
async def test_no_restricted_mutations(monkeypatch, text, code):
    from app.voice.order_targets import blocked_mutation

    factory = MagicMock()
    monkeypatch.setattr(client_ui, "get_chat_model", factory)
    assert blocked_mutation(text) == code
    for history in (
        [],
        [({"action": "observe"}, {"view": {"nodes": [{"ref": "r1", "risk": "free"}]}})],
    ):
        result = await client_ui.plan_order(text, "home", history)
        assert result["intent"] == "blocked"
        assert not any(
            result[key] for key in ("choice", "screen", "goal", "plan", "steps", "tools")
        )
    factory.assert_not_called()


@pytest.mark.parametrize(
    "text",
    [
        "Open my emergency contact",
        "Abre mi contacto de emergencia",
        "Change the theme and show my emergency contact",
        "Show my paired watch",
        "Abre WhatsApp",
        "Show my WhatsApp settings",
        "Ver los pasos de mi reloj",
        "Show a pair of shoes and my watch",
        "Ver mi cita",
        "Muestra mi agenda de citas",
        "Show my schedule of appointments",
        "Cancel the timer and show my appointment",
        "Show my appointments",
        "Cancela el temporizador",
        "¿A qué hora es mi reserva?",
        "Cambia mi objetivo",
    ],
)
def test_appointment_read_or_unrelated_action(text):
    from app.voice.order_targets import blocked_mutation

    assert blocked_mutation(text) is None


@pytest.mark.parametrize(
    "node",
    [
        {"capability": "pair"},
        {"name": "Pair device"},
        {"capability": "reschedule"},
        {"name": "Cancelar cita"},
        {"name": "Book appointment"},
    ],
)
def test_restricted_control_is_blocked_even_when_mislabeled_free(node):
    view = {"nodes": [{"ref": "r1", "risk": "free", **node}]}
    assert not client_ui.control_view(view)["controls"]
    result = validated(Order(steps=[Step(op="tap", ref="r1", value="")]), "Eso", view)
    assert result["intent"] == "blocked" and not result["choice"]


@pytest.mark.asyncio
async def test_one_call(monkeypatch):
    model = MagicMock()
    request = AsyncMock(return_value=Order(steps=[Step(op="scroll", ref="r1", value="down")]))
    model.with_structured_output.return_value.ainvoke = request
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **kwargs: model)
    view = {"nodes": [{"risk": "free", "ref": "r1", "role": "scroll"}]}
    history = [({"action": "observe"}, {"view": view, "status": "observed", "remaining": 12})]
    result = await client_ui.plan_order("baja", "home", history)
    assert result["choice"] == {"action": "scroll", "ref": "r1", "value": "down"}
    request.assert_awaited_once()
    view["nodes"][0]["dataOnly"] = True
    assert (await client_ui.plan_order("baja", "home", history))["intent"] == "blocked"
    request.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        await client_ui.plan_order("baja", "home", history)


def test_wire(monkeypatch):
    from app.core.config import get_settings
    from app.llm.factory import get_chat_model

    monkeypatch.setattr(get_settings(), "anthropic_api_key", "fixture")
    model = get_chat_model(provider="anthropic", model="claude-haiku-5-5", temperature=0.8)
    body = model._get_request_payload("hola")
    assert body["thinking"] == {"type": "disabled"}
    assert body["output_config"]["effort"] == "low"
    assert not {"temperature", "top_p", "budget_tokens"}.intersection(body)
    model.with_structured_output(Order, method="json_schema")


def test_visible_labels_after_provider_privacy(monkeypatch):
    import json

    from langchain_core.messages import HumanMessage

    from app.core.config import get_settings
    from app.llm.factory import get_chat_model

    monkeypatch.setattr(get_settings(), "anthropic_api_key", "fixture")
    model = get_chat_model(provider="anthropic", model="claude-haiku-5-5")
    attrs = {"role": "button", "risk": "free", "ref": "r2"}
    projection = client_ui.control_view(
        {
            "nodes": [
                {**attrs, "name": "Ver pendientes", "value": "private", "user_id": "private"},
                {**attrs, "name": "private", "risk": "blocked"},
                {**attrs, "name": "private", "dataOnly": True},
                {**attrs, "name": "Abrir user@example.com"},
            ]
        }
    )
    body = model._get_request_payload([HumanMessage(content=json.dumps(projection))])
    data = body["messages"][0]["content"]
    assert "Ver pendientes" in data and "private" not in data and "user@example.com" not in data


def test_blocked_has_no_ref():
    projection = client_ui.control_view(
        {
            "nodes": [
                {"risk": "blocked", "ref": "hidden", "name": "Teléfono", "value": "private"},
                {"risk": "blocked", "ref": "hidden", "name": "Persona privada"},
            ]
        }
    )
    assert projection == {"controls": [], "restricciones": ["Teléfono"]}


@pytest.mark.asyncio
async def test_semantic_goal_is_not_a_device_ref(monkeypatch):
    from app.voice.order import Operation, Sequence

    model = MagicMock()
    request = AsyncMock(return_value=Sequence(steps=[Operation(op="meal_history", value="")]))
    model.with_structured_output.return_value.ainvoke = request
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **kwargs: model)
    result = await client_ui.plan_order("abre mi historial de alimentación", {}, [])
    assert result["choice"] is None and result["intent"] == "ui"
    assert result["screen"] == "wellness-diet" and result["steps"] == [
        {"action": "tap", "goal": "meal_history", "label": "Historial"}
    ]
    request.assert_awaited_once()
    request.return_value = Sequence(steps=[Operation(op="clarify", value="screen")])
    ambiguous = await client_ui.plan_order("Muéstrame el viernes", "", [])
    assert ambiguous["intent"] == "clarify" and ambiguous["question"] == "¿En qué sección?"
    assert not any(ambiguous[k] for k in ("steps", "tools", "choice", "plan", "screen"))
    request.return_value = Sequence(steps=[Operation(op="wellness-supplements", value="")])
    route = await client_ui.plan_order("Ve a suplementos", "", [])
    assert route["screen"] == "wellness-supplements" and route["intent"] == "navigate"
    raw = MagicMock(response_metadata={"stop_reason": "max_tokens"})
    request.return_value = {"raw": raw, "parsed": None}
    with pytest.raises(ValueError, match="truncated_plan"):
        await client_ui.plan_order("ver comidas", "", [])


@pytest.mark.asyncio
async def test_short_ref_bound_to_observation(monkeypatch):
    model = MagicMock()
    req = AsyncMock(return_value=Order(steps=[Step(op="tap", ref="r1", value="")]))
    model.with_structured_output.return_value.ainvoke = req
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **kwargs: model)
    history = [
        (
            {"action": "observe"},
            {
                "view": {
                    "nodes": [{"name": "Ver perfil", "ref": "opaque-123", "risk": "free"}],
                    "next": 7,
                }
            },
        )
    ]
    result = await client_ui.plan_order("Ver perfil", "home", history)
    assert result["choice"]["ref"] == "opaque-123"
    assert "opaque-123" not in req.await_args.args[0][1].content
    req.return_value = decision(("clarify", ""))
    assert (await client_ui.plan_order("Ver más", "home", history))["choice"] == {
        "action": "observe",
        "offset": 7,
    }


def test_strict_catalog():
    from app.voice.order import Operation, Sequence

    schema = Sequence.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["Operation"]["additionalProperties"] is False
    assert schema["$defs"]["Operation"]["required"] == ["op"]
    assert Sequence.model_validate({"steps": [{"op": "contact_view"}]}).expand().screen == (
        "wellness-emergency"
    )
    with pytest.raises(ValidationError):
        Operation.model_validate({"op": "contact_view", "ref": "inventada"})
    with pytest.raises(ValidationError):
        Operation(op="Abrir menú", value="")


def test_masked_device_capability():
    projection = client_ui.control_view(
        {
            "nodes": [
                {
                    "risk": "blocked",
                    "ref": "hidden",
                    "name": "[restringido]",
                    "capability": "phone",
                },
                {"risk": "blocked", "ref": "hidden", "capability": "private"},
                {"risk": "confirm", "ref": "external", "name": "Publicar", "dataOnly": True},
            ]
        }
    )
    assert projection == {"controls": [], "restricciones": ["phone"]}
