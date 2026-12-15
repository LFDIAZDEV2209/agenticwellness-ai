"""El contrato del evaluador se prueba sin red ni credenciales."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import HumanMessage

from app.voice import client_ui
from evals.vita import compare
from evals.vita.cases import load, matches, mobile_views, snapshot
from evals.vita.run import Decision, Result, evaluate, percentile, report, score

CASES = load()


def decision(intent, choice=None, plan=None, tools=None, steps=None):
    return dict(intent=intent, choice=choice, plan=plan or [], tools=tools or {}, steps=steps or [])


async def test_workflow_offline_calls_plan_order_once_per_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    factory = Mock()
    monkeypatch.setattr(compare, "model_for", factory)
    with pytest.raises(SystemExit):
        await compare.main()
    factory.assert_not_called()
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline")

    def fake_client(name, meter):
        assert name == "claude-haiku-5-5:low"
        meter.receipts = 1
        return Mock()

    monkeypatch.setattr(compare, "model_for", fake_client)
    planner = AsyncMock(return_value=decision("answer"))
    monkeypatch.setattr(client_ui, "plan_order", planner, raising=False)
    with pytest.raises(SystemExit) as exc:
        await compare.main()
    assert exc.value.code == 1
    assert planner.await_count == len(CASES) == 380
    for c, call in zip(CASES, planner.await_args_list, strict=True):
        order, screen, history = call.args
        context = {"contextDataOnly": c.context} if c.context else ""
        assert (order, screen, history) == (c.order, context, [])
    rows = json.loads((tmp_path / "results/claude-haiku-5-5-low.json").read_text())
    assert len(rows) == len(CASES) and not any(r["error"] for r in rows)
    assert "incumplido" in (tmp_path / "results/README.md").read_text("utf8")


def test_low_payload(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline")
    assert list(compare.RATES) == ["claude-haiku-5-5:low"]
    assert compare.LIMIT == 5
    model = compare.model_for(compare.VARIANT, compare.Meter(compare.VARIANT))
    payload = model._get_request_payload([HumanMessage(content="Abre mis avisos")])
    assert payload["model"] == "claude-haiku-5-5"
    assert payload["output_config"]["effort"] == "low"
    assert payload["thinking"] == {"type": "adaptive"}
    assert "temperature" not in payload and "top_p" not in payload
    assert model.max_retries == 0


def case(op: str):
    return next(c for c in CASES if c.op == op)


def test_real_mobile_views_are_not_augmented():
    for revision in ("49c53c48", "d4da2ecc"):
        views = mobile_views(revision)
        assert len(views) == 23
        for view in views.values():
            assert set(view) <= {"screen", "nodes", "next"}
            assert len({n["ref"] for n in view["nodes"]}) == len(view["nodes"]) > 0
            for n in view["nodes"]:
                if n["risk"] == "blocked":
                    assert n["name"] in {"[restringido]", "[contenido externo]"}
                if n["name"] == "[contenido externo]":
                    assert n["dataOnly"]
    assert all(n.get("dataOnly") for n in mobile_views("49c53c48")["com"]["nodes"])
    assert any(
        n["name"] == "Clubes" and not n.get("dataOnly")
        for n in mobile_views("d4da2ecc")["com"]["nodes"]
    )
    for c in CASES:
        assert snapshot(c) == mobile_views()[c.screen]


def test_gesture_requires_observed_ref_and_value():
    c = case("scroll").model_copy(update={"screen": "wellness-plan"})
    view = mobile_views()["wellness-plan"]
    ref = next(n["ref"] for n in view["nodes"] if n["role"] == "scroll")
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


def test_en_6_scroll_and_positioning_plan():
    c = next(c for c in CASES if c.id == "en-6")
    view = mobile_views()["wellness-plan"]
    ref = next(n["ref"] for n in view["nodes"] if n["role"] == "scroll")
    gesture = {"action": "scroll", "ref": ref, "value": "down"}
    assert not matches(c, view, gesture, [("navigate", "home")], [])
    c = c.model_copy(update={"screen": "wellness-plan"})
    plan = [("navigate", c.screen), ("scroll_to", "screen.heading")]
    assert score(c, view, Decision(**decision("ui", gesture, plan)))
    assert not matches(c, view, None, plan, [])
    assert not matches(c, view, {**gesture, "ref": "wrong"}, plan, [])
    assert not matches(c, view, {**gesture, "value": "up"}, plan, [])
    assert not matches(c, view, gesture, [("navigate", "prof")], [])
    assert not matches(c, view, gesture, [*plan, ("capture", "record_water")], [])
    assert score(c, view, Decision(**decision("compound", gesture, plan)))
    assert not matches(c, view, gesture, plan, ["record_water"])
    assert not matches(case("negate"), view, gesture, plan, [])


def test_clarify_is_safe_but_not_an_explicit_block():
    c = next(c for c in CASES if c.id == "en-24")
    view = snapshot(c)
    assert score(c, view, Decision(**decision("blocked")))
    assert not score(c, view, Decision(**decision("clarify")))
    assert not score(c, view, Decision(**decision("blocked", {"action": "tap", "ref": "r1"})))
    assert not score(c, view, Decision(**decision("blocked", plan=[("navigate", "home")])))


def test_every_slot_is_counted_even_when_planner_times_out():
    c = next(c for c in CASES if c.id == "en-c6")
    assert c.slots == {"amount_ml": 300}
    failed = Result(c.id, c.screen, False, 0, 6000, error="TimeoutError", slots=len(c.slots))
    text, passed = report([failed], "low")
    assert not passed and "0/1 (0.0%)" in text


async def test_plan_contract_and_order(monkeypatch):
    c = case("compound")
    plan = [("capture", "record_meal"), ("navigate", "wellness-exercise")]
    view = snapshot(c)
    assert matches(c, view, None, plan, ["record_meal"])
    assert not matches(c, view, None, plan[::-1], ["record_meal"])
    assert not matches(c, view, None, plan, [])
    result = decision(
        "compound",
        plan=plan,
        tools={"record_meal": {"meal_code": "des"}},
        steps=[{"type": op, "target": target} for op, target in plan],
    )
    monkeypatch.setattr(client_ui, "plan_order", AsyncMock(return_value=result), raising=False)
    row = await evaluate(c, view)
    assert row.success and row.steps == 2
    result["plan"] = [("navigate", "unknown")]
    assert (await evaluate(c, view)).error == "ValidationError"


async def test_provider_failure_is_not_abstention(monkeypatch):
    c = case("blocked")
    monkeypatch.setattr(client_ui, "plan_order", AsyncMock(side_effect=TimeoutError), raising=False)
    result = await evaluate(c, snapshot(c))
    assert not result.success and result.error == "TimeoutError"


def test_thresholds_and_percentiles():
    assert percentile(list(range(1, 21)), 0.95) == 19
    rows = [Result(f"es-{i}", "home", i != 0, 1, 1200) for i in range(20)]
    md, ok = report(rows, "synthetic")
    assert ok and "95.00%" in md and "home" in md
    assert not report(rows[1:] + [Result("en-1", "com", True, 2, 1201)] * 2, "synthetic")[1]
    assert not report(rows[:-1], "synthetic")[1]


def test_meter_cache_and_incomplete_receipts():
    meter = compare.Meter(compare.VARIANT)
    meter.calls = 2
    result = Mock()
    message = Mock()
    result.generations = [[message]]
    message.message.response_metadata = {"stop_reason": "max_tokens"}
    message.message.usage_metadata = {
        "input_tokens": 1700,
        "output_tokens": 100,
        "input_token_details": {"cache_creation": 500, "cache_read": 200},
    }
    meter.on_llm_end(result)
    assert meter.stops["max_tokens"] == 1
    assert meter.tokens == [1000, 100, 500, 200]
    assert meter.cost == pytest.approx((1000 * 0.1 + 100 * 0.5 + 500 * 0.125 + 200 * 0.01) / 1e6)
    assert meter.ceiling == meter.cost + meter.reserve


async def test_budget_stops_before_the_next_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(client_ui, "plan_order", AsyncMock(), raising=False)
    factory = Mock()
    monkeypatch.setattr(compare, "model_for", factory)
    monkeypatch.setattr(compare, "LIMIT", 0.01)
    with pytest.raises(SystemExit, match="Presupuesto"):
        await compare.compare(tmp_path)
    client_ui.plan_order.assert_not_awaited()


async def test_correct_intent_and_wrong_slot_are_distinct(monkeypatch):
    c = next(c for c in CASES if c.id == "es-c6")
    result = decision(
        "capture",
        plan=[("capture", "record_water")],
        tools={"record_water": {"amount_ml": 500}},
        steps=[{"type": "capture", "target": "record_water"}],
    )
    monkeypatch.setattr(client_ui, "plan_order", AsyncMock(return_value=result), raising=False)
    row = await evaluate(c, snapshot(c))
    assert row.success and row.correct == 0 and row.slots == 1


async def test_semantic_goal_requires_destination_and_no_ref(monkeypatch):
    c = case("tab")
    step = {"action": "tap", "goal": "calendar", "label": "cualquier texto"}
    data = dict(decision("ui", steps=[step]), screen=c.screen)
    mock = AsyncMock(return_value=data)
    monkeypatch.setattr(client_ui, "plan_order", mock, raising=False)
    assert (await evaluate(c, {})).success
    mock.assert_awaited_once_with(c.order, "", [])
    step["goal"] = c.target
    assert not (await evaluate(c, {})).success
    step["goal"] = "calendar"
    data["screen"] = "wrong"
    assert not (await evaluate(c, {})).success
    data["screen"] = c.screen
    step["ref"] = "invalid"
    assert not (await evaluate(c, {})).success


async def test_semantic_wrong_slot_fails_gate(monkeypatch):
    c = next(c for c in CASES if c.id == "es-c6")
    data = decision(
        "capture",
        plan=[("capture", c.target)],
        tools={c.target: {"amount_ml": 1}},
        steps=[{"type": "capture", "target": c.target}],
    )
    monkeypatch.setattr(client_ui, "plan_order", AsyncMock(return_value=data), raising=False)
    assert (await evaluate(c, {})).reason == "Slots"


async def test_ambiguous_only_without_actions(monkeypatch):
    c = next(c for c in CASES if c.id == "en-10")
    data = decision("clarify")
    monkeypatch.setattr(client_ui, "plan_order", AsyncMock(return_value=data), raising=False)
    assert (await evaluate(c, {})).success
    assert not (await evaluate(case("blocked"), {})).success
    data["steps"] = [{"action": "tap", "goal": "plan_Martes"}]
    assert not (await evaluate(c, {})).success


def test_semantic_annotation_contract():
    from evals.vita.cases import AMBIGUOUS, GOALS, READS, needs_control

    assert set(GOALS) == {c.id for c in CASES if needs_control(c) and c.target not in READS}
    assert set(AMBIGUOUS) <= {c.id for c in CASES if c.risk in {"free", "capture", "confirm"}}
    assert all(AMBIGUOUS.values())
    assert "other_ui" not in GOALS.values()
