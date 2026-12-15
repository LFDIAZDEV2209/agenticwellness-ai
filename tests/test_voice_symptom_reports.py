import pytest

from app.voice.client_ui import status_reply
from app.voice.itinerary import first_observation, resume


@pytest.mark.parametrize("goal", ["symptom_history", "symptom_report"])
def test_symptom_reports(goal):
    start = first_observation({"screen": "wellness-symptoms", "steps": [{"goal": goal}]})
    assert start == {"action": "observe", "value": "medications|" + goal}
    tab = dict(name="Reportes", ref="r2", role="tab", risk="free")
    view = dict(screen="medications", nodes=[dict(tab, name="Historial", ref="r1"), tab])
    history = [(start, dict(status="observed", view=view))]
    tap = resume(history, view)
    assert tap == {"action": "tap", "ref": "r2"}
    for bad in [
        dict(dataOnly=True),
        dict(disabled=True),
        dict(role="button"),
        dict(risk="confirm"),
    ]:
        assert resume(history, dict(view, nodes=[dict(tab, **bad)])) is None
    for count in ("2", "texto externo", None):
        after = dict(view, nodes=[dict(tab, value=count)])
        chain = [*history, (tap, dict(status="changed", view=after))]
        assert resume(chain, after) is None
        assert status_reply(chain, True) == (
            "I found 2 symptom reports." if count == "2" else "The screen changed."
        )
        assert status_reply(chain, False) == (
            "Encontré 2 reportes de síntomas." if count == "2" else "La pantalla cambió."
        )
