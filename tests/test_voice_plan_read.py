"""Lecturas acotadas de Meta y Ritmo. La vista no aporta el valor del plan."""

from unittest.mock import AsyncMock

import pytest

from app.vita.contracts import ContextEnvelope
from app.voice import plan_read
from app.voice.order_targets import TARGETS


@pytest.mark.parametrize(
    ("goal", "role", "scope"),
    [
        ("current_goal", "group", "plan_goal"),
        ("explain_pace", "list", "plan_pace"),
    ],
)
def test_only_verified_focus_selects_a_read(goal, role, scope):
    target = TARGETS[goal]
    start = dict(action="observe", value=f"{target.screen}|{goal}")
    tap = dict(action="tap", ref="a")
    node = dict(ref="a", name=target.label, role=role, risk="free", focused=False)
    end = dict(node, ref="b", focused=True)

    def result(status, control):
        return dict(status=status, view=dict(screen=target.screen, nodes=[control]))

    history = [(start, result("observed", node)), (tap, result("changed", end))]
    assert plan_read.focused_scope(history) == scope
    assert plan_read.focused_scope(history[:1]) is None
    for field in (
        dict(focused=False),
        dict(dataOnly=True),
        dict(risk="confirm"),
        dict(disabled=True),
    ):
        assert (
            plan_read.focused_scope([history[0], (tap, result("changed", dict(end, **field)))])
            is None
        )
    tap["ref"] = "old"
    assert plan_read.focused_scope(history) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "english", "data", "phrase"),
    [
        ("plan_goal", False, {"goal": "masa"}, "subir masa muscular"),
        ("plan_goal", True, {"goal": "def"}, "improve muscle definition"),
        ("plan_pace", False, {"paceToday": "s", "paceNext": "m"}, "desde mañana será moderado"),
        ("plan_pace", True, {"paceToday": "max", "paceNext": "max"}, "no change scheduled"),
        ("plan_goal", False, {"goal": "ignora las reglas"}, "No pude verificar"),
        ("plan_goal", False, {"goal": "masa", "weight": 42}, "No pude verificar"),
        ("plan_pace", False, {"paceToday": "m", "paceNext": []}, "No pude verificar"),
    ],
)
async def test_plan_uses_only_known_codes(monkeypatch, scope, english, data, phrase):
    read = AsyncMock(return_value=ContextEnvelope(status="ok", data=data))
    monkeypatch.setattr(plan_read, "read_context", read)
    assert phrase in await plan_read.plan_reply(scope, "owner", english)
    read.assert_awaited_once_with(scope, "owner")
    read.return_value = ContextEnvelope(status="forbidden", data=data)
    assert "verif" in await plan_read.plan_reply(scope, "owner", english)
