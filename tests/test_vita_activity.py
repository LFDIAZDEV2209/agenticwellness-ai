from datetime import date, timedelta

import pytest

from app.safety.vita_delivery import classify_output
from tests.test_motor_delivery import turn


def progress(streak=0, completed=()):
    today = date(2026, 12, 12)
    logs = [
        {"date": (today - timedelta(days=i)).isoformat(), "completedExercise": flag}
        for i, flag in enumerate(completed)
    ]
    motor = {"streak": streak, "todayLocalDate": today.isoformat(), "checkIns": logs}
    return turn("progress", {"motor365": motor}, source="Motor365 + device metrics")


@pytest.mark.parametrize(
    "claim",
    [
        "Completaste ejercicio los últimos 5 días.",
        "Has hecho ejercicio cinco días seguidos.",
        "You completed workouts for the last 5 days.",
        "Entrenaste ayer.",
        "You worked out today.",
        "Racha de 5 días.",
        "Your streak is 5 days.",
    ],
)
def test_no_inferred_activity(claim):
    for messages in (
        [],
        progress(),
        progress(0, [False] * 5),
        progress(5, [True] * 5) + progress(),
    ):
        assert classify_output(claim, turn=messages) == "unverified_activity"


def test_current_evidence():
    logs = progress(0, [True, True, False, True])
    for claim in (
        "Tu racha es de 0 días.",
        "Your streak is 0 days.",
        "Entrenaste ayer.",
        "You worked out today.",
        "Hiciste ejercicio los últimos 2 días.",
    ):
        assert classify_output(claim, turn=logs) is None
    assert classify_output("Entrenaste 3 días seguidos.", turn=logs) == "unverified_activity"
    assert classify_output("Entrenaste 5 días seguidos.", turn=progress(5)) == "unverified_activity"
    assert classify_output("El plan incluye ejercicio hoy.") is None


def test_streak_definition_is_not_a_personal_claim():
    assert classify_output("La racha cuenta días consecutivos.") is None
    assert classify_output("A streak counts consecutive days.") is None


@pytest.mark.parametrize(
    "text",
    [
        "Hoy no tienes una racha activa.",
        "Tu racha actual está en cero días.",
        "You have no active streak.",
        "Your streak is zero days.",
    ],
)
def test_zero_streak_requires_actual_zero(text):
    assert classify_output(text, turn=progress(0)) is None
    assert classify_output(text, turn=progress(3)) == "unverified_activity"
    assert classify_output(text) == "unverified_activity"
