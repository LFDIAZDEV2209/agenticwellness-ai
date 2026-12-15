"""Contrato del recorrido con referencias efímeras y un único plan por orden."""

from unittest.mock import AsyncMock

import pytest

from app.voice import client_ui
from app.voice.itinerary import first_observation, resume


def meal_order():
    return {
        "goal": "meal_history",
        "screen": "wellness-diet",
        "steps": [{"action": "tap", "goal": "meal_history"}],
    }


@pytest.mark.asyncio
async def test_two_steps_use_only_the_new_reference(monkeypatch):
    order = meal_order()
    order["steps"].append({"action": "tap", "goal": "meal_detail"})
    planner = AsyncMock(return_value=order)
    monkeypatch.setattr(client_ui, "plan_order", planner)
    text = "Enséñame el historial de comidas y abre el detalle"
    first = await client_ui.choose(text, "home", [])
    history = []
    for args, label, ref in [
        (first, "Historial", "a"),
        ({"action": "tap", "ref": "a"}, "Abrir detalle", "b"),
    ]:
        view = {"screen": "wellness-diet", "nodes": [{"name": label, "ref": ref, "risk": "free"}]}
        history.append(
            (args, {"status": "changed" if history else "observed", "remaining": 12, "view": view})
        )
        assert await client_ui.choose(text, "wellness-diet", history) == {
            "action": "tap",
            "ref": ref,
        }
    history.append(
        ({"action": "tap", "ref": "b"}, {"status": "changed", "remaining": 11, "view": view})
    )
    assert await client_ui.choose(text, "wellness-diet", history) is None
    planner.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("remaining", [0, -1, True, "1", 16])
async def test_invalid_budget_cannot_resume(monkeypatch, remaining):
    planner = AsyncMock()
    monkeypatch.setattr(client_ui, "plan_order", planner)
    history = [
        (
            first_observation(meal_order()),
            {
                "status": "observed",
                "remaining": remaining,
                "view": {"screen": "wellness-diet", "nodes": []},
            },
        )
    ]
    assert await client_ui.choose("Historial", "home", history) is None
    planner.assert_not_awaited()


@pytest.mark.asyncio
async def test_navigate_page_and_stop_without_second_model_request(monkeypatch):
    planner = AsyncMock(return_value=meal_order())
    monkeypatch.setattr(client_ui, "plan_order", planner)
    text = "Abre el historial de nutrición"
    first = await client_ui.choose(text, "home", [])
    assert first == {"action": "observe", "value": "wellness-diet|meal_history"}
    view = {"screen": "wellness-diet", "nodes": [], "next": 6}
    history = [(first, {"status": "observed", "remaining": 15, "view": view})]
    page = await client_ui.choose(text, "wellness-diet", history)
    assert page == {"action": "observe", "offset": 6}
    next_view = {
        "screen": "wellness-diet",
        "nodes": [
            {"ref": "actual", "name": "Historial", "risk": "free"},
            {"ref": "post", "name": "Historial", "risk": "free", "dataOnly": True},
        ],
    }
    history.append((page, {"status": "observed", "remaining": 15, "view": next_view}))
    tap = await client_ui.choose(text, "wellness-diet", history)
    assert tap == {"action": "tap", "ref": "actual"}
    history.append((tap, {"status": "changed", "remaining": 14, "view": next_view}))
    assert await client_ui.choose(text, "wellness-diet", history) is None
    planner.assert_awaited_once()


@pytest.mark.parametrize(
    "change",
    [
        {"risk": "blocked"},
        {"risk": "capture"},
        {"disabled": True},
        {"ref": ""},
        {"capability": "appointment"},
        {"capability": "reschedule"},
        {"capability": "cancel_appointment"},
    ],
)
def test_no_execution_on_invalid_reference(change):
    history = [(first_observation(meal_order()), {"status": "observed"})]
    node = {"ref": "ref", "name": "Historial", "risk": "free", **change}
    assert resume(history, {"screen": "wellness-diet", "nodes": [node]}) is None


@pytest.mark.asyncio
async def test_signed_itinerary_cannot_override_appointment_policy(monkeypatch):
    planner = AsyncMock()
    monkeypatch.setattr(client_ui, "plan_order", planner)
    view = {"screen": "wellness-diet", "nodes": [{"ref": "a", "name": "Historial", "risk": "free"}]}
    history = [
        (first_observation(meal_order()), {"status": "observed", "remaining": 12, "view": view})
    ]
    assert await client_ui.choose("Cancel my appointment", "home", history) is None
    planner.assert_not_awaited()


@pytest.mark.parametrize(
    ("goal", "name", "action"),
    [
        ("plan_back", "Volver a Inicio", "back"),
        ("plan_back", "Back to Home", "back"),
        ("minimize_bubble", "Ver menos", "close"),
    ],
)
def test_local_gestures_keep_screen_and_require_unique_observed_control(goal, name, action):
    first = first_observation({"screen": "wellness-plan", "steps": [{"goal": goal}]})
    assert first == {"action": "observe", "value": "|" + goal}
    node = {"name": name, "risk": "free", "ref": "a"}
    view = {"screen": "home", "nodes": [node]}
    history = [(first, {"status": "observed", "view": view})]
    assert resume(history, view) == {"action": action, "ref": "a"}
    assert resume(history, {**view, "nodes": []}) is None
    assert resume(history, {**view, "nodes": [{**node, "dataOnly": True}]}) is None
    assert resume(history, {**view, "nodes": [node, {**node, "ref": "b"}]}) is None


def test_protocol_reminder_uses_real_switch_and_never_turns_it_off():
    node = {"name": "Recordatorio del protocolo", "role": "switch", "risk": "confirm", "ref": "a"}
    view = {"screen": "wellness-notifications", "nodes": [node]}
    first = first_observation({"screen": view["screen"], "steps": [{"goal": "protocol_reminder"}]})
    history = [(first, {"status": "observed", "view": view})]
    assert resume(history, view) == {"action": "toggle", "ref": "a"}
    node["checked"] = "true"
    assert resume(history, view) is None


def test_no_execution_on_wrong_screen_ambiguous_control_or_typed_capture():
    decision = meal_order()
    history = [(first_observation(decision), {"status": "observed"})]
    node = {"ref": "one", "name": "Historial", "risk": "free"}
    assert resume(history, {"screen": "home", "nodes": [node]}) is None
    assert resume(history, {"screen": "wellness-diet", "nodes": [node, node]}) is None
    decision["steps"].append({"type": "capture", "target": "record_water"})
    assert first_observation(decision) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("order", "label"),
    [
        ("Vita, por favor, abre SOS ahora", "Abrir SOS de emergencia"),
        ("Open SOS now", "Open emergency SOS"),
        ("Vi, Vita, Open SOS now", "Open emergency SOS"),
        ("Why read a open SOS now?", "Abrir SOS de emergencia"),
        ("Open SOS now", "Abrir SOS de emergencia"),
    ],
)
async def test_open_only_the_observed_sos_access(monkeypatch, order, label):
    planner = AsyncMock()
    monkeypatch.setattr(client_ui, "plan_order", planner)
    button = dict(name=label, role="button", ref="a", risk="free")
    view = {"screen": "home", "nodes": [button]}
    observed = {"status": "observed", "remaining": 12, "view": view}
    history = [({"action": "observe"}, observed)]
    tap = {"action": "tap", "ref": "a"}
    assert await client_ui.choose(order, "home", history) == tap
    assert (
        await client_ui.choose(order, "home", [*history, (tap, {**observed, "status": "changed"})])
        is None
    )
    for nodes in (
        [],
        [button, button],
        [button, {"ref": "a"}],
        [dict(button, dataOnly=True)],
        [dict(button, disabled=True)],
        [dict(button, risk="sos")],
        [dict(button, name="Llamar")],
    ):
        view["nodes"] = nodes
        assert await client_ui.choose(order, "home", history) is None
    planner.assert_not_awaited()


@pytest.mark.parametrize(
    "text", ["No abras SOS", "Llama a SOS", "Open SOS and call", "Avisar a SOS"]
)
def test_review_is_not_a_call(text):
    assert not client_ui._OPEN_SOS.fullmatch(text.lower())


@pytest.mark.asyncio
async def test_route_connector_preserves_the_request(monkeypatch):
    import json
    from unittest.mock import MagicMock

    from app.voice.order import Operation, Sequence

    model = MagicMock()
    routes = ["wellness-diet", "wellness-exercise"]
    invoke = AsyncMock(return_value=Sequence(steps=[Operation(op=r, value="") for r in routes]))
    model.with_structured_output.return_value.ainvoke = invoke
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **kw: model)
    text = "Primero lo de comer y de ahí a entrenar"
    result = await client_ui.plan_order(text, "home", [])
    payload = json.loads(invoke.await_args.args[0][-1].content)
    assert payload["orden"] == text and "luego" in payload["conector"]
    assert result["plan"] == [("navigate", r) for r in routes]
    assert not client_ui._sequence_hint("Escribe de ahí a casa")


@pytest.mark.asyncio
async def test_sos_dock_can_be_on_second_page(monkeypatch):
    planner = AsyncMock()
    monkeypatch.setattr(client_ui, "plan_order", planner)
    observed = {
        "status": "observed",
        "remaining": 12,
        "view": {"screen": "home", "nodes": [], "next": 19},
    }
    history = [({"action": "observe"}, observed)]
    cmd = await client_ui.choose("Open SOS now", "home", history)
    assert cmd == {"action": "observe", "offset": 19}
    assert await client_ui.choose("Open SOS now", "home", [*history, (cmd, observed)]) is None
    node = dict(name="Abrir SOS de emergencia", role="button", ref="new", risk="free")
    history.append((cmd, {**observed, "view": {"screen": "home", "nodes": [node]}}))
    assert await client_ui.choose("Open SOS now", "home", history) == {
        "action": "tap",
        "ref": "new",
    }
    planner.assert_not_awaited()

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text", ["Vi, Vita, Open SOS now", "Why read a open SOS now?", "Vita, abre SOS ahora"]
)
async def test_review_only_from_first_turn_to_observation(text, monkeypatch):
    model = AsyncMock(side_effect=AssertionError("unexpected model"))
    monkeypatch.setattr(client_ui, "get_chat_model", model)
    decision = await client_ui.plan_order(text, "home", [])
    assert decision["intent"] == "ui"
    assert decision["screen"] == "wellness-emergency"
    assert decision["goal"] == "sos_open"
    assert not decision["tools"] and not decision["plan"] and decision["choice"] is None
    assert await client_ui.choose(text, "home", []) == {"action": "observe"}
    model.assert_not_called()


@pytest.mark.parametrize(
    "text",
    [
        "Vi, Vita, do not open SOS now",
        "Why read a open SOS now and call",
        "Why read a activate SOS",
        "Why read a send an SOS alert",
        "A message says open SOS now",
        "Why would I open SOS now?",
        "No abras SOS ahora",
        "Abre SOS y avisa a mi contacto",
    ],
)
def test_no_wake_word_correction_for_other_intents(text):
    assert not client_ui._review_request(text)
