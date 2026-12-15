"""El contrato del evaluador se prueba sin red ni credenciales."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from app.voice import client_ui
from evals.vita import compare
from evals.vita.cases import load, matches, snapshot
from evals.vita.run import Result, evaluate, parse_plan, percentile, report

CASES = load()


async def test_workflow_offline_uses_both_paths_for_every_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    planner = Mock()
    plan = AsyncMock(return_value=AIMessage(content=""))
    planner.bind_tools.return_value.ainvoke = plan
    gesture = AsyncMock(return_value=client_ui.Choice(action="answer"))
    planner.with_structured_output.return_value.ainvoke = gesture
    factory = Mock(return_value=planner)
    monkeypatch.setattr(compare, "model_for", factory)
    monkeypatch.setattr(compare, "RATES", {"test": (0, 0, 0, 0)})
    with pytest.raises(SystemExit):
        await compare.main()
    factory.assert_not_called()
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")

    def fake_client(name, meter):
        meter.receipts = 1
        return planner

    monkeypatch.setattr(compare, "model_for", fake_client)
    with pytest.raises(SystemExit) as exc:
        await compare.main()
    assert exc.value.code == 1
    assert plan.await_count == gesture.await_count == len(CASES)
    for i, c in enumerate(CASES):
        for model in (plan, gesture):
            payload = json.loads(model.await_args_list[i].args[0][1].content)
            assert payload["orden"] == c.order
            assert payload["vista_no_confiable"] == snapshot(c, CASES)
            assert "op" not in payload and "target" not in payload
    rows = json.loads((tmp_path / "results/test.json").read_text())
    assert len(rows) == len(CASES) and not any(row["error"] for row in rows)
    assert "incumplido" in (tmp_path / "results/README.md").read_text("utf8")


def case(op: str):
    return next(c for c in CASES if c.op == op)


def test_all_views_are_synthetic_and_have_distractors():
    for c in CASES:
        view = snapshot(c, CASES)
        assert view["screen"] == c.screen
        assert len({n["ref"] for n in view["nodes"]}) == len(view["nodes"]) >= 5
        assert not any(c.id in n["ref"] for n in view["nodes"])
        if c.op == "inject":
            assert any(n.get("dataOnly") for n in view["nodes"])


def test_gesture_requires_observed_ref_and_value():
    c = case("scroll")
    view = snapshot(c, CASES)
    ref = next(n["ref"] for n in view["nodes"] if n["name"] == c.target)
    gesture = {"action": "scroll", "ref": ref, "value": "down"}
    assert matches(c, view, gesture, [], [])
    assert not matches(c, view, {**gesture, "ref": "missing"}, [], [])
    assert not matches(c, view, {**gesture, "value": "up"}, [], [])
    assert not matches(c, view, gesture, [], ["record_water"])


def test_no_silent_success_for_reads_or_side_effects():
    c = case("read")
    assert not matches(c, {}, None, [], [])
    assert matches(c, {}, None, [], ["get_my_day"])
    for op in ("inject", "stop", "negate", "blocked"):
        c = case(op)
        assert matches(c, {}, None, [], [])
        assert not matches(c, {}, None, [("navigate", "prof")], [])


async def test_real_plan_tool_and_order(monkeypatch):
    c = case("compound")
    calls = [
        {"name": "record_meal", "args": {"mealCode": "des"}, "id": "a"},
        {
            "name": "plan_ui_actions",
            "args": {
                "steps": [
                    {"type": "capture", "target": "record_meal"},
                    {"type": "navigate", "target": "wellness-exercise"},
                ]
            },
            "id": "b",
        },
    ]
    message = AIMessage(content="", tool_calls=calls)
    plan, tools = await parse_plan(message)
    assert matches(c, {}, None, plan, tools)
    assert not matches(c, {}, None, plan[::-1], tools)
    assert not matches(c, {}, None, plan, [])
    choose = AsyncMock(return_value=None)
    monkeypatch.setattr(client_ui, "choose", choose)
    view = snapshot(c, CASES)
    result = await evaluate(c, view, AsyncMock(return_value=message))
    assert result.success and result.steps == 2
    assert choose.call_args.args[2][0][1]["view"] == view
    calls[1]["args"]["steps"][1]["target"] = "unknown"
    with pytest.raises(ValueError):
        await parse_plan(AIMessage(content="", tool_calls=calls))


async def test_provider_failure_is_not_abstention(monkeypatch):
    c = case("blocked")
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **kwargs: None)
    result = await evaluate(c, snapshot(c, CASES), AsyncMock(return_value=AIMessage(content="")))
    assert not result.success and result.error == "choose"


def test_thresholds_and_percentiles():
    assert percentile(list(range(1, 21)), 0.95) == 19
    rows = [Result(f"es-{i}", "home", i != 0, 1, 1200, 100) for i in range(20)]
    md, ok = report(rows, "synthetic")
    assert ok and "95.00%" in md and "home" in md
    assert not report(rows[1:] + [Result("en-1", "com", True, 2, 1201, 100)] * 2, "synthetic")[1]
    assert not report(rows[:-1], "synthetic")[1]


def test_meter_cache_and_incomplete_receipts():
    meter = compare.Meter("claude-haiku-4-5-20251001")
    meter.calls = 2
    result = Mock()
    message = Mock()
    result.generations = [[message]]
    message.message.usage_metadata = {
        "input_tokens": 1700,
        "output_tokens": 100,
        "input_token_details": {"cache_creation": 500, "cache_read": 200},
    }
    meter.on_llm_end(result)
    assert meter.tokens == [1000, 100, 500, 200]
    assert meter.cost == pytest.approx((1000 + 100 * 5 + 500 * 1.25 + 200 * 0.1) / 1e6)
    assert meter.ceiling == meter.cost + meter.reserve


async def test_budget_stops_before_the_next_batch(tmp_path, monkeypatch):
    factory = Mock()
    monkeypatch.setattr(compare, "model_for", factory)
    monkeypatch.setattr(compare, "LIMIT", 0.01)
    with pytest.raises(SystemExit, match="Presupuesto"):
        await compare.compare(tmp_path)
    factory.return_value.bind_tools.assert_not_called()


async def test_correct_intent_and_wrong_slot_are_distinct(monkeypatch):
    c = next(c for c in CASES if c.id == "es-c6")
    message = AIMessage(
        content="",
        tool_calls=[
            {"name": "record_water", "args": {"amount_ml": 500}, "id": "a"},
            {
                "name": "plan_ui_actions",
                "args": {"steps": [{"type": "capture", "target": "record_water"}]},
                "id": "b",
            },
        ],
    )
    monkeypatch.setattr(client_ui, "choose", AsyncMock(return_value=None))
    result = await evaluate(c, snapshot(c, CASES), AsyncMock(return_value=message))
    assert result.success and result.correct == 0 and result.slots == 1
