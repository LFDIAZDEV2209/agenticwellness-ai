import json

import httpx
import pytest

from scripts.vita_actions_smoke import matches_meal, matches_session, matches_streak, run

MEAL = {
    "name": {"es": "desayuno"},
    "options": [
        {
            "items": [
                {"name": {"es": "Yogur griego"}, "grams": 175},
                {"name": {"es": "Pan integral"}, "grams": 50},
            ]
        }
    ],
}
SESSION = {"name": {"es": "Movilidad"}, "minutes": 17}
MENU = "**Yogur griego** (175 g), Pan integral: 50 gramos."


@pytest.mark.parametrize(
    "text",
    [
        "Yogur griego 50 g, Pan integral 175 g",
        "Yogur griego 1175 g, Pan integral 50 g",
        "Yogur griego 175 g, Pan integral 50 mg",
        MENU + " Fruta 20 g",
        MENU + " [REDACTADO]",
    ],
)
def test_meal_does_not_mix_or_invent_portions(text):
    assert not matches_meal(text, MEAL)


def test_day_numbers_are_not_evidence_for_activity_or_streak():
    assert not matches_session("Día 17. Movilidad 117 minutos.", SESSION)
    assert matches_session("Movilidad 17 minutos. Inicio 5 min, resto 12 min.", SESSION)
    assert not matches_session("Movilidad 25 minutos. Fase de 17 min.", SESSION)
    assert not matches_session("Fuerza 17 min", SESSION)
    assert not matches_streak("Tienes 0 puntos. Tu racha es de 10 días.", 0)


@pytest.mark.parametrize("rollover", [False, True])
def test_motor_mode_checks_same_day_without_proposing_changes(rollover, capsys):
    dates = iter(["today", "tomorrow" if rollover else "today"])
    replies = iter([MENU, "Movilidad 17 minutos", "Tu racha actual es de 0 días."])

    def respond(request):
        if request.method == "GET":
            assert request.url.path == "/people/me/plan"
            return httpx.Response(
                200,
                json={
                    "todayLocalDate": next(dates),
                    "mealPlan": {"meals": [MEAL]},
                    "exercise": SESSION,
                    "streak": 0,
                },
            )
        assert request.url.path == "/chat"
        assert not json.loads(request.content)["message"].startswith("Registra")
        return httpx.Response(200, json={"reply": next(replies)})

    with httpx.Client(
        base_url="https://test.invalid", transport=httpx.MockTransport(respond)
    ) as client:
        assert run(client, None, None, False, motor=True) == int(rollover)
    assert "Yogur" not in capsys.readouterr().out
