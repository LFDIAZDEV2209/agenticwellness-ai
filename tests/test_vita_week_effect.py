"""El oráculo del período requiere referencia, toque y selección del filtro real."""

import pytest

from evals.vita.autopilot.driver import _week_scroll
from evals.vita.autopilot.judge import judge
from evals.vita.cases import load


@pytest.mark.parametrize("case_id", ["es-30", "en-30"])
def test_week_only_allows_unique_scroll(case_id):
    case = next(c for c in load() if c.id == case_id)
    panel = dict(ref="p", role="scroll", position=0, risk="free")
    cmd = dict(action="scroll", value="down", ref="p")
    view = dict(screen=case.screen, nodes=[panel])
    assert _week_scroll(case, cmd, view)
    assert not _week_scroll(case, {**cmd, "value": "up"}, view)
    assert not _week_scroll(case, {**cmd, "ref": "stale"}, view)
    for attrs in (dict(dataOnly=True), dict(risk="confirm"), dict(disabled=True)):
        assert not _week_scroll(case, cmd, {**view, "nodes": [{**panel, **attrs}]})
    assert not _week_scroll(case, cmd, {**view, "nodes": [panel, panel]})


def test_only_final_tap_on_real_filter_passes():
    case = next(c for c in load() if c.id == "es-30")
    step = dict(action="scroll", status="changed", before=case.screen, after=case.screen)
    steps = [step, {**step, "action": "tap"}]
    browser = dict(actions=steps, writes=0, fault="", network=[], screen=case.screen)
    row = dict(
        browser=browser, approved=False, semantic=True, matched_ref=True, delta=[0], intent="ui"
    )
    assert judge(case, row) == "periodo_no_verificado"
    browser["weekSelected"] = True
    assert judge(case, row) == "ok"
    row["matched_ref"] = False
    assert judge(case, row) == "referencia_incorrecta"
    row["matched_ref"] = True
    steps.pop()
    assert judge(case, row) == "secuencia_incompleta"
