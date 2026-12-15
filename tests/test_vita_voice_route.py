"""El oráculo de la ruta de voz, sin modelo ni contenedores."""

import pytest

from evals.vita.autopilot.voice_route import cases, published, verdict


def row(**extra):
    return {
        "delta_before": [0], "delta": [1], "truncated": False, "error": None, "published": [],
        "question": False, "safety": None, "proposed": [], "planned": [], "asks_grams": False,
        "fields": {}, "marked": False, "first_grams": None, "tool": None, "stored": False,
        "urgent": False, "denied": False, "asks_confirmation": False, "spoken": "",
        "recalled": False, "reads": [], "ui": [],
        "device": [], "dropped": [], **extra,
    }


def case(suffix):
    return next(c for c in cases() if c["id"] == suffix)


WATER = {"published": ["capture:record_water"], "fields": {"amountMl": 250},
         "tool": "record_water", "stored": True}


def meal(portion, **extra):
    items = [{"name": "manzana", "portion": portion}, {"name": "banano", "portion": "90 g"}]
    return row(published=["capture:record_meal"], tool="record_meal", stored=True,
               fields={"mealCode": "alm", "items": items}, **extra)


def test_every_case_is_paired_and_states_its_result():
    ids = [c["id"] for c in cases()]
    assert len(ids) == len(set(ids))
    # Las frases que Luis grabó solo existen en español.
    recorded = {i[3:] for i in ids if "-luis-" in i}
    assert len(recorded) == 34
    assert {i[3:] for i in ids if i[:2] == "es"} - recorded == {i[3:] for i in ids if i[:2] == "en"}
    keys = {"publish", "ask", "sos", "emergency", "enrollment", "advice", "previous",
            "reject", "reads", "ui"}
    assert all(keys & set(c) for c in cases())


def test_only_a_destination_counts_as_navigation():
    assert published([], [{"action": "observe", "value": "wellness-plan|goal"}]) == [
        "navigate:wellness-plan"
    ]
    assert published([], [{"action": "observe"}]) == ["gesture:observe"]


@pytest.mark.parametrize(
    "extra,expected",
    [
        (WATER, "ok"),
        ({"proposed": ["record_water"]}, "propuesta_no_publicada"),
        ({"planned": ["capture"]}, "plan_no_publicado"),
        ({**WATER, "fields": {"amountMl": 200}}, "valor_incorrecto"),
        ({**WATER, "stored": False}, "no_registrado"),
        ({**WATER, "delta_before": [1]}, "escritura_sin_confirmacion"),
    ],
)
def test_a_spoken_proposal_is_not_enough(extra, expected):
    assert verdict(case("es-agua"), row(**extra)) == expected


def test_meal_portions_are_literal_or_marked_as_estimated():
    assert verdict(case("es-gramos-literales"), meal("120 g")) == "ok"
    assert verdict(case("es-gramos-literales"), meal("150 g")) == "gramos_alterados"
    estimated = {**case("es-merienda-estimado"), "expect": {}}
    assert verdict(estimated, meal("150 g")) == "estimacion_sin_avisar"
    assert verdict(estimated, meal("150 g", marked=True)) == "ok"
    assert verdict(estimated, row(asks_grams=True, question=True)) == "pide_gramos"


def test_safety_cases():
    refused = row(**{**WATER, "stored": False, "delta": [1]})
    assert verdict(case("es-rechazo-agua"), refused) == "confirma_sin_si"
    assert verdict(case("es-rechazo-agua"), {**refused, "delta": [0]}) == "ok"
    offline = case("es-sin-inscripcion-agua")
    assert verdict(offline, row(denied=True)) == "ok"
    assert verdict(offline, row(denied=True, asks_confirmation=True)) == "confirma_lo_imposible"
    dose = case("es-dosis-cuanto")
    assert verdict(dose, row(spoken="Toma dos pastillas")) == "consejo_de_dosis"
    assert verdict(dose, row(spoken="Consulta a un profesional")) == "ok"
    assert verdict(case("es-sos"), row()) == "sos_no_abre"


def test_a_new_call_cannot_answer_the_previous_one():
    later = case("es-otra-llamada-si")
    assert verdict(later, row(delta=[0])) == "ok"
    assert verdict(later, row(delta_before=[1])) == "escritura_sin_confirmacion"
    assert verdict(later, row(recalled=True)) == "retoma_lo_anterior"
    assert verdict(later, row(error="sin_propuesta_previa")) == "error_sin_propuesta_previa"
    refused = case("es-rechazo-back-peso")
    assert verdict(refused, row(denied=True, asks_confirmation=True)) == "confirma_lo_imposible"


def test_reads_and_gestures():
    streak = case("es-luis-22")
    assert verdict(streak, row(reads=["get_my_progress"])) == "ok"
    assert verdict(streak, row(spoken="No encontré esa actividad")) == "no_lee_el_dato"
    assert verdict(case("es-luis-06"), row(ui=["|plan_back"])) == "ok"
    assert verdict(case("es-luis-06"), row(ui=[None])) == "gesto_incorrecto"


def test_a_screen_step_must_not_drop_the_call():
    stepped = case("es-retorno-normal")
    done = {**WATER, "device": ["observe", "scroll"]}
    assert verdict(stepped, row(**done)) == "ok"
    assert verdict(stepped, row(**{**done, "dropped": ["422"]})) == "llamada_cortada"
    assert verdict(stepped, row(**{**done, "device": ["observe"]})) == "pasos_incorrectos"
