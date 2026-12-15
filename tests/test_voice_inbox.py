"""Notificaciones. Abrir no consume el aviso y nunca equivale a marcar todos."""

import pytest

from app.voice.itinerary import resume

SCREEN = "wellness-notifications"
OPEN = dict(name="Ver avisos", risk="free", ref="entry", role="button")
CARD = dict(name="Guardar leído", risk="confirm", ref="unique", role="button")


def result(status, *nodes):
    return dict(status=status, remaining=12, view=dict(screen=SCREEN, nodes=list(nodes)))


def start(goal):
    return (dict(action="observe", value=f"{SCREEN}|{goal}"), result("observed", OPEN))


def next_step(history):
    return resume(history, history[-1][1]["view"])


@pytest.mark.parametrize("goal", ["read_notifications", "mark_read"])
def test_inbox_opens_once_then_only_explicit_mark(goal):
    history = [start(goal)]
    entry = next_step(history)
    assert entry == {"action": "tap", "ref": "entry"}
    history.append((entry, result("changed", CARD)))
    if goal == "read_notifications":
        assert next_step(history) is None
    else:
        gesture = next_step(history)
        assert gesture == {"action": "tap", "ref": "unique"}
        history.append((gesture, result("changed", CARD)))
        assert next_step(history) is None


@pytest.mark.parametrize(
    "nodes",
    [
        [],
        [OPEN],
        [dict(CARD, name="Marcar todas como leídas")],
        [CARD, dict(CARD, ref="second")],
        [dict(CARD, risk="free")],
        [dict(CARD, dataOnly=True)],
        [dict(CARD, disabled=True)],
    ],
)
def test_inbox_stops_without_one_confirmable_unread(nodes):
    history = [start("mark_read")]
    history.append((next_step(history), result("changed", *nodes)))
    assert next_step(history) is None
