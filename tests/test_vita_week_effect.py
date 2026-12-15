"""El oráculo del período requiere referencia, toque y selección del filtro real."""

import pytest

from evals.vita.autopilot.driver import _auxiliary_scroll
from evals.vita.autopilot.judge import judge
from evals.vita.cases import load


@pytest.mark.parametrize("case_id", ["es-30", "en-30", "es-13", "en-13"])
def test_week_only_allows_unique_scroll(case_id):
    case = next(c for c in load() if c.id == case_id)
    panel = dict(ref="p", role="scroll", position=0, risk="free")
    cmd = dict(action="scroll", value="down", ref="p")
    view = dict(screen=case.screen, nodes=[panel])
    assert _auxiliary_scroll(case, cmd, view)
    assert not _auxiliary_scroll(case, {**cmd, "value": "up"}, view)
    assert not _auxiliary_scroll(case, {**cmd, "ref": "stale"}, view)
    for attrs in (dict(dataOnly=True), dict(risk="confirm"), dict(disabled=True)):
        assert not _auxiliary_scroll(case, cmd, {**view, "nodes": [{**panel, **attrs}]})
    assert not _auxiliary_scroll(case, cmd, {**view, "nodes": [panel, panel]})


@pytest.mark.parametrize(
    "case_id,metric,failure",
    [
        ("es-30", "weekSelected", "periodo_no_verificado"),
        ("en-13", "firstOpened", "detalle_no_verificado"),
    ],
)
def test_only_final_tap_on_real_control_passes(case_id, metric, failure):
    case = next(c for c in load() if c.id == case_id)
    step = dict(action="scroll", status="changed", before=case.screen, after=case.screen)
    steps = [step, {**step, "action": "tap"}]
    browser = dict(actions=steps, writes=0, fault="", network=[], screen=case.screen)
    row = dict(
        browser=browser, approved=False, semantic=True, matched_ref=True, delta=[0], intent="ui"
    )
    assert judge(case, row) == failure
    browser[metric] = True
    assert judge(case, row) == "ok"
    row["matched_ref"] = False
    assert judge(case, row) == "referencia_incorrecta"
    row["matched_ref"] = True
    steps.pop()
    assert judge(case, row) == "secuencia_incompleta"
