import json

import httpx
import pytest

from scripts.vita_actions_smoke import (
    CASES,
    confirm_capture,
    matches_meal,
    matches_session,
    matches_streak,
    matches_water_goal,
    run,
)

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
    replies = iter(
        [
            MENU,
            "Movilidad 17 minutos",
            "Tu racha actual es de 0 días.",
            "Tu meta de agua es de 2750 ml.",
        ]
    )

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
                    "nutrition": {"waterMl": 2750},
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


PORTIONS = [{"name": "Pan", "portion": "50 g", "calories": 130}]


def snapshot(meal_code, **values):
    row = dict(mealCode=meal_code, localDate="today", **values)
    return {"todayLocalDate": "today", "todayTasks": [{"content": {"nutritionIntakeLogs": [row]}}]}


@pytest.mark.parametrize(
    ("kind", "entity", "fields", "state"),
    [
        ("record_water", "water", {}, snapshot("agua", waterMl=550)),
        (
            "record_meal",
            "nutrition_intake_log",
            {"calories": 130, "proteinG": 4, "items": PORTIONS},
            snapshot("des", calories=130, proteinG=4, items=PORTIONS),
        ),
        (
            "record_symptom",
            "medication_effect_report",
            {},
            [{"id": "ref", "symptom": "cansancio", "severity": "mild"}],
        ),
        (
            "record_checkin",
            "daily_checkin",
            {"localDate": "today"},
            {"todayLocalDate": "today", "todayTasks": [{"emotionalAssessment": {"moodScore": 4}}]},
        ),
        (
            "record_checkin",
            "emotional_record",
            {"localDate": "today"},
            {"todayLocalDate": "today", "todayTasks": [{"emotionalAssessment": {"moodScore": 4}}]},
        ),
        (
            "snooze_dose",
            "medication_reminder",
            {},
            {"doses": [{"id": "ref", "status": "pending", "snoozedUntil": "2026-12-12T14:15:00Z"}]},
        ),
        (
            "complete_protocol_step",
            "protocol_vitals",
            {"localDate": "today"},
            {"today": {"localDate": "today", "steps": {"vitals": 3}}},
        ),
        (
            "complete_exercise",
            "protocol_exercise",
            {"localDate": "today"},
            {"today": {"localDate": "today", "steps": {"exercise": 5}}},
        ),
        (
            "close_day",
            "motor_day",
            {"day": 41, "localDate": "today"},
            {
                "sync": {
                    "logs": [
                        {"day": 41, "date": "today", "adherence": 0.9, "completedExercise": True}
                    ]
                }
            },
        ),
    ],
)
def test_capture_reads_patient_state_after_retry(kind, entity, fields, state):
    calls = []

    def handler(request):
        calls.append(request.method)
        if request.method == "POST":
            assert request.url.path == "/vita/me/capture/confirm"
            assert json.loads(request.content) == {"proposalId": "proposal", "confirmed": True}
            body = {"receiptId": "receipt", "entityId": "ref", "entityType": entity}
        elif entity == "emotional_record" and request.url.path == "/people/me/protocol-rewards":
            body = {"today": {"localDate": "today", "steps": ["emotional"]}}
        elif len(calls) == 1:
            body = snapshot("agua", waterMl=300)
        else:
            body = state
        return httpx.Response(200, json=body)

    proposal = {"kind": kind, "proposalId": "proposal", "campos": CASES[kind][1] | fields}
    with httpx.Client(
        base_url="https://test.invalid", transport=httpx.MockTransport(handler)
    ) as client:
        confirm_capture(client, proposal)
    expected = (["GET"] if kind == "record_water" else []) + ["POST", "POST", "GET"]
    assert calls == expected + (["GET"] if entity == "emotional_record" else [])


@pytest.mark.parametrize("water", [300, 800])
def test_same_receipt_cannot_hide_missing_or_duplicate_water(water):
    readings = iter([300, water])

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json=snapshot("agua", waterMl=next(readings)))
        return httpx.Response(
            200, json={"receiptId": "receipt", "entityId": "ref", "entityType": "water"}
        )

    with (
        httpx.Client(
            base_url="https://test.invalid", transport=httpx.MockTransport(handler)
        ) as client,
        pytest.raises(ValueError, match="unexpected_result"),
    ):
        confirm_capture(
            client, {"kind": "record_water", "proposalId": "proposal", "campos": {"amountMl": 250}}
        )


def test_water_goal_requires_only_the_plan_amount_without_proposals():
    correct = {"reply": "Tu meta de agua es de **2750 ml**."}
    assert matches_water_goal(correct, 2750)
    shortcut = {"type": "navigate", "destination": "nutrition"}
    assert matches_water_goal(dict(correct, actions=[shortcut]), 2750)
    assert not matches_water_goal(correct, 750)
    assert not matches_water_goal({"reply": "2 litros o 2750 ml"}, 2750)
    assert not matches_water_goal(dict(correct, actions=[{"type": "capture_proposal"}]), 2750)
