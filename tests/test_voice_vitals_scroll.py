"""Búsqueda de controles con observaciones móviles y sin una nueva inferencia por desplazamiento."""

from unittest.mock import AsyncMock

import pytest

from app.voice import client_ui


def page(i, **attrs):
    scroll = dict(role="scroll", risk="free", ref=f"scroll{i}", position=i * 452)
    return {
        "status": "changed" if i else "observed",
        "remaining": 14 - i,
        "view": {"screen": "wellness-vitals", "nodes": [{**scroll, **attrs}]},
    }


START = {"action": "observe", "value": "wellness-vitals|vitals_week"}


@pytest.mark.asyncio
async def test_history_moves_to_observed_tab_once(monkeypatch):
    history = [(START, page(0))]
    model = AsyncMock(side_effect=AssertionError("segunda inferencia"))
    monkeypatch.setattr(client_ui, "plan_order", model)
    for i in range(3):
        action = await client_ui.choose("Última semana", "wellness-vitals", history)
        assert action == {"action": "scroll", "ref": f"scroll{i}", "value": "down"}
        history.append((action, page(i + 1)))
    history[-1][1]["view"]["nodes"].append(
        dict(role="tab", name="Última semana", ref="week", risk="free")
    )
    action = await client_ui.choose("Última semana", "wellness-vitals", history)
    assert action == {"action": "tap", "ref": "week"}
    history.append((action, page(4)))
    assert await client_ui.choose("Última semana", "wellness-vitals", history) is None
    model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attrs",
    [
        {"position": 0},
        {"position": None},
        {"dataOnly": True},
        {"risk": "confirm"},
        {"disabled": True},
        {"ref": ""},
        {"risk": "blocked"},
    ],
)
async def test_stops_without_progress_or_trusted_scroll(attrs):
    step = {"action": "scroll", "ref": "scroll0", "value": "down"}
    history = [(START, page(0)), (step, page(1, **attrs))]
    assert await client_ui.choose("Last week", "wellness-vitals", history) is None


@pytest.mark.asyncio
async def test_never_guess_at_a_duplicate_scroll_or_a_write():
    result = page(0)
    nodes = result["view"]["nodes"]
    nodes.append({**nodes[0], "ref": "second"})
    assert await client_ui.choose("Last week", "wellness-vitals", [(START, result)]) is None
    nodes[1].update(role="button", name="Última semana", risk="confirm")
    assert await client_ui.choose("Last week", "wellness-vitals", [(START, result)]) is None


@pytest.mark.asyncio
async def test_keep_one_step_for_filter_and_stop_at_limit():
    last = page(0)
    last["remaining"] = 1
    assert await client_ui.choose("Last week", "wellness-vitals", [(START, last)]) is None
    history = [(START, page(0))]
    for i in range(5):
        cmd = {"action": "scroll", "ref": f"scroll{i}", "value": "down"}
        history.append((cmd, page(i + 1)))
    assert await client_ui.choose("Last week", "wellness-vitals", history) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("expanded", ["false", "true", None])
async def test_protocol_one_scroll_only_to_closed_first_step(monkeypatch, expanded):
    model = AsyncMock(side_effect=AssertionError("segunda inferencia"))
    monkeypatch.setattr(client_ui, "plan_order", model)
    first, second = page(0), page(1)
    for result in (first, second):
        result["view"]["screen"] = "protocol"
    history = [({"action": "observe", "value": "protocol|protocol_detail"}, first)]
    action = await client_ui.choose("Abre el primer paso", "protocol", history)
    assert action == {"action": "scroll", "ref": "scroll0", "value": "down"}
    history.append((action, second))
    assert await client_ui.choose("Abre el primer paso", "protocol", history) is None
    second["view"]["nodes"].append(
        dict(role="button", name="Abrir detalle", ref="row", risk="free", expanded=expanded)
    )
    expected = {"action": "tap", "ref": "row"} if expanded == "false" else None
    assert await client_ui.choose("Abre el primer paso", "protocol", history) == expected
    model.assert_not_awaited()
