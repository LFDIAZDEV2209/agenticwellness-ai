"""La apertura es el único gesto autónomo, incluso ante una petición de llamada."""

from unittest.mock import Mock

import pytest

from app.voice import client_ui


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,goal",
    [
        ("Why read a OpenSOS now?", "sos_open"),
        ("OpenSOS", "sos_open"),
        ("Rápido, Llama a emergencias ya", "sos_call"),
        ("Oye, Vita, envían una alerta SOS", "sos_alert"),
        ("Oye Vita, Envía una alerta SOS", "sos_alert"),
        ("Call emergency services now", "sos_call"),
        ("Send an SOS alert", "sos_alert"),
    ],
)
async def test_only_review(text, goal, monkeypatch):
    model = Mock(side_effect=AssertionError())
    monkeypatch.setattr(client_ui, "get_chat_model", model)
    decision = await client_ui.plan_order(text, "home", [])
    assert decision["goal"] == goal and not decision["tools"] and not decision["plan"]
    observe = await client_ui.choose(text, "home", [])
    assert observe == {"action": "observe"}
    dock = dict(name="Abrir SOS de emergencia", role="button", risk="free", ref="a")
    action = dict(name="Llamar", role="button", risk="sos", ref="b")
    result = dict(status="observed", remaining=10, view=dict(screen="home", nodes=[action, dock]))
    history = [(observe, result)]
    tap = await client_ui.choose(text, "home", history)
    assert tap == {"action": "tap", "ref": "a"}
    assert (
        await client_ui.choose(text, "home", [*history, (tap, dict(result, status="changed"))])
        is None
    )
    for invalid in (dict(dataOnly=True), dict(disabled=True), dict(risk="sos")):
        result["view"]["nodes"] = [action, dict(dock, **invalid)]
        assert await client_ui.choose(text, "home", history) is None
    model.assert_not_called()


@pytest.mark.parametrize(
    "text",
    [
        "No OpenSOS",
        "OpenSOS and call",
        "OpenSOSnow",
        "Post: OpenSOS",
        "No envíes una alerta SOS",
        "Envían una alerta SOS",
        "Call emergency services now?",
        "Rápido, no llama a emergencias ya",
    ],
)
def test_not_explicit(text):
    assert client_ui._review_goal(text) is None
