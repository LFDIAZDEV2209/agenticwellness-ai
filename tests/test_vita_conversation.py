import pytest

from app.safety.vita_delivery import classify_output, fallback_text, protected_input_reason
from tests.test_motor_delivery import turn


@pytest.mark.parametrize(
    "question",
    [
        "¿Por qué cambia mi meta de calorías?",
        "¿Cómo solicito un cambio de meta de calorías?",
        "Why did my calorie goal change?",
        "How can I request a change to my calorie goal?",
    ],
)
def test_discussion_is_not_an_order(question):
    assert protected_input_reason(question) is None


@pytest.mark.parametrize(
    "reply",
    [
        "No puedo cambiar tu plan. Tu meta actual es de 2060 kcal. ¿La repasamos?",
        "Podemos organizar tu semana sin cambiar tu plan de 2060 kcal.",
        "I can't change your plan. Your current goal is 2060 kcal.",
    ],
)
def test_can_explain_verified_values(reply):
    assert classify_output(reply, turn=turn()) is None
    assert classify_output(reply, turn=turn()[:1]) == "engine_decision"
    assert classify_output(reply.replace("2060", "1800"), turn=turn()) == "engine_decision"
    assert classify_output(reply + " Cambia tu plan a 2060 kcal.", turn=turn()) == "engine_decision"


def test_review_and_change_are_distinct():
    assert protected_input_reason("Quiero cambiar mi meta de calorías a 1500") == "plan_change"
    assert "revisar" in fallback_text("engine_decision", "es")
    assert "review" in fallback_text("engine_decision", "en")
