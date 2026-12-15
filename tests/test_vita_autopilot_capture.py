"""La matriz conserva la intención y solo propone capturas ejecutables."""

from unittest.mock import AsyncMock, Mock

import pytest

from evals.vita.autopilot.driver import Run
from evals.vita.cases import load


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case_id", "tool", "fields"),
    [
        ("es-36", "record_symptom", {"symptom": "dolor de cabeza"}),
        ("en-36", "record_symptom", {}),
        ("es-64", "snooze_dose", {}),
        ("en-64", "snooze_dose", {}),
        ("en-63", "record_prn_dose", {}),
    ],
)
async def test_incomplete_capture_remains_pending_without_post(case_id, tool, fields):
    run = Run.__new__(Run)
    run.budget = True
    run.case = next(c for c in load() if c.id == case_id)
    run.row = {}
    run.task = {"follow": None}
    run.api = Mock()
    run.infer = AsyncMock(
        return_value=dict(
            intent="capture",
            screen=run.case.screen,
            plan=[("capture", tool)],
            tools={tool: fields},
            steps=[{"type": "capture", "target": tool}],
            choice=None,
        )
    )
    assert await run.plan(run.case.screen) == {}
    assert run.row["intent"] == "clarify"
    assert run.row["missing_field"] == tool
    run.api.assert_not_called()


def test_named_prn_uses_backend_contract():
    run = Run.__new__(Run)
    run.turn = "turn"
    run.meta = {"now": "2026-12-15T13:10:00Z"}
    run.api = Mock(return_value={})
    run.propose("record_prn_dose", {"name": "Producto QA"})
    path, body = run.api.call_args.args
    assert path == "capture/propose"
    assert body["prnName"] == "Producto QA"
