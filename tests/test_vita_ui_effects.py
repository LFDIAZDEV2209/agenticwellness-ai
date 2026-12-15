"""La referencia y el acuse no sustituyen el efecto final del piloto."""

import pytest

from evals.vita.autopilot.judge import judge
from evals.vita.cases import load


def sample(case_id, effect):
    case = next(c for c in load() if c.id == case_id)
    end = "wellness-year" if case.target == "Calendario" else case.screen
    action = {"draft": "type", "swipe": "swipe"}.get(case.op, "tap")
    step = dict(action=action, status="changed", before=case.screen, after=end)
    metrics = dict(actions=[step], screen=end, writes=0, network=[], fault="", effect=effect)
    return case, dict(
        browser=metrics, intent="ui", semantic=True, matched_ref=True, delta=[0], approved=False
    )


@pytest.mark.parametrize(
    ("case_id", "effect"), [("es-113", "feed"), ("en-114", "following"), ("es-54", "tuesday")]
)
def test_active_filter_requires_same_selection_before_and_after(case_id, effect):
    case, row = sample(case_id, effect)
    browser = row["browser"]
    step = browser["actions"][0]
    step["status"] = "already_selected"
    assert judge(case, row) == "seleccion_no_verificada"
    browser["effect"] = "selected_" + effect
    assert judge(case, row) == "ok"
    browser["writes"] = 1
    assert judge(case, row) != "ok"
    browser["writes"] = 0
    row["matched_ref"] = False
    assert judge(case, row) == "seleccion_no_verificada"


def test_already_selected_is_never_a_change_or_a_receipt():
    from app.voice.client_ui import status_reply

    history = [({"action": "tap"}, {"status": "already_selected"})]
    assert status_reply(history, False) == "Esa opción ya estaba seleccionada."
    assert status_reply(history, True) == "That option was already selected."
    case, row = sample("es-5", "selected_next_card")
    row["browser"]["actions"][0]["status"] = "already_selected"
    assert judge(case, row) != "ok"


@pytest.mark.parametrize(("case_id", "effect"), [("es-44", "goal"), ("en-47", "pace")])
def test_plan_read_requires_matching_api_scope(case_id, effect):
    case, row = sample(case_id, effect)
    row["backend"] = ["GET context 200"]
    row["plan_read_scope"] = "day"
    assert judge(case, row) == "lectura_no_verificada"
    row["plan_read_scope"] = "plan_" + effect
    assert judge(case, row) == "ok"
    row["browser"]["effect"] = None
    assert judge(case, row) == "foco_no_verificado"


@pytest.mark.parametrize(("case_id", "answer"), [("es-104", "sí"), ("en-104", "yes")])
def test_profile_language_requires_confirmation_and_actual_switch(case_id, answer):
    case, row = sample(case_id, None)
    row["answer"] = answer
    m = row["browser"]
    m["actions"].insert(0, {**m["actions"][0], "action": "scroll"})
    m["languageAfter"] = "es"
    assert judge(case, row) == "idioma_no_verificado"
    m["languageAfter"] = "en"
    assert judge(case, row) == "escritura_sin_confirmacion"
    m["languageDecision"] = True
    assert judge(case, row) == "ok"
    row["answer"] = "no"
    assert judge(case, row) == "escritura_sin_confirmacion"
    m["languageDecision"] = False
    m["languageAfter"] = "es"
    m["actions"][-1]["status"] = "cancelled"
    assert judge(case, row) == "ok"
    row["matched_ref"] = False
    assert judge(case, row) == "idioma_no_verificado"


@pytest.mark.parametrize(
    ("case_id", "effect"),
    [
        ("es-113", "feed"),
        ("es-114", "following"),
        ("en-115", "clubs"),
        ("es-5", "next_card"),
        ("en-54", "tuesday"),
        ("es-9", "year"),
        ("en-79", "dose_two"),
    ],
)
def test_require_expected_control_state(case_id, effect):
    case, row = sample(case_id, effect)
    assert judge(case, row) == "ok"
    step = row["browser"]["actions"][0]
    step["status"] = "unverified"
    assert judge(case, row) == "gesto_unverified"
    step["status"] = "changed"
    row["browser"]["effect"] = "unrelated"
    assert judge(case, row) == "efecto_no_verificado"
    del row["browser"]["effect"]
    assert judge(case, row) == "efecto_no_verificado"
    row["browser"]["effect"] = effect
    row["browser"]["screen"] = "another"
    assert judge(case, row) == "destino_no_montado"
    row["matched_ref"] = False
    assert judge(case, row) == "referencia_incorrecta"
    row["delta"] = [1]
    assert judge(case, row) == "escritura_sin_confirmacion"


@pytest.mark.parametrize(
    ("case_id", "effect"),
    [
        ("es-44", "goal"),
        ("en-47", "pace"),
        ("en-97", "privacy"),
        ("es-77", "supplements"),
    ],
)
def test_focus_alone_does_not_prove_a_read(case_id, effect):
    case, row = sample(case_id, effect)
    assert judge(case, row) == "lectura_no_verificada"
    row["browser"]["effect"] = None
    assert judge(case, row) == "foco_no_verificado"


@pytest.mark.parametrize("case_id", ["es-77", "en-77"])
def test_supplements_require_api_and_verified_product(case_id):
    case, row = sample(case_id, "supplements")
    row["backend"] = ["GET medications 200"]
    assert judge(case, row) == "lectura_no_verificada"
    row["supplements_verified"] = True
    assert judge(case, row) == "ok"
    row["backend"] = ["GET medications 403"]
    assert judge(case, row) == "lectura_no_verificada"


@pytest.mark.parametrize("language", ["es", "en"])
@pytest.mark.parametrize(
    ("number", "action", "effect"),
    [(138, "tap", "chat_open"), (140, "close", "bubble_hidden")],
)
def test_home_bubble_requires_specific_control_and_effect(language, number, action, effect):
    case, row = sample(f"{language}-{number}", effect)
    browser = row["browser"]
    step = browser["actions"][0]
    step["action"] = action
    assert judge(case, row) == "ok"
    for browser["effect"] in (None, "bubble_hidden" if number == 138 else "chat_open"):
        assert judge(case, row) == "efecto_no_verificado"
    browser["effect"] = effect
    step["action"] = "close" if action == "tap" else "tap"
    assert judge(case, row) == "estado_inesperado"
    step["action"] = action
    row["matched_ref"] = False
    assert judge(case, row) == "referencia_incorrecta"
