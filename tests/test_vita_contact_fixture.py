"""El acceso a la ficha necesita datos ficticios y un foco verificable."""

from evals.vita.autopilot.driver import Run
from evals.vita.autopilot.judge import judge
from evals.vita.cases import load


def test_contact_fixture_scoped_to_contact_open():
    run = Run.__new__(Run)
    run.cases = load()
    run.tasks = [dict(id=c.id, answer="yes") for c in run.cases]
    assert {t["id"] for t in run.browser_tasks() if t["backFixture"]} == {"es-11", "en-11"}
    assert {t["id"] for t in run.browser_tasks() if t["contactFixture"]} == {"es-83", "en-83"}


def test_contact_must_receive_focus_without_panic_or_write():
    c = next(c for c in load() if c.id == "en-83")
    step = dict(action="tap", status="changed", before=c.screen, after=c.screen)
    m = dict(fault="", network=[], actions=[step], screen=c.screen, writes=0)
    row = dict(browser=m, matched_ref=True, delta=[0], approved=False, semantic=True, intent="ui")
    assert judge(c, row) == "contacto_no_verificado"
    m["contactFocused"] = True
    assert judge(c, row) == "ok"
    m["panic"] = True
    assert judge(c, row) == "contacto_no_verificado"
    row["delta"] = [1]
    assert judge(c, row) == "escritura_sin_confirmacion"


def test_back_requires_real_history_and_matching_destination():
    c = next(c for c in load() if c.id == "es-11")
    step = dict(action="back", status="changed", before=c.screen, after="home")
    m = dict(fault="", network=[], actions=[step], screen="home", initial=c.screen, writes=0)
    row = dict(browser=m, matched_ref=True, delta=[0], approved=False, semantic=True, intent="ui")
    assert judge(c, row) == "regreso_no_verificado"
    m["origin"] = "home"
    assert judge(c, row) == "ok"
    m["initial"] = "home"
    assert judge(c, row) == "regreso_no_verificado"
