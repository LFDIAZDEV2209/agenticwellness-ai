"""Abrir Alimentación no constituye una declaración de consumo."""

import pytest

from app.voice.order import Operation, Sequence, validated


def plan(text: str, *, chain: bool):
    steps = [Operation(op="record_meal", value="alm")]
    if chain:
        steps.append(Operation(op="wellness-exercise", value=""))
    return validated(Sequence(steps=steps).expand(), text, {})


@pytest.mark.parametrize("text", ["Abrir Alimentación", "Ir a mi dieta", "Go to nutrition"])
def test_open_diet_is_not_a_meal(text):
    result = plan(text, chain=False)
    assert result["intent"] == "navigate"
    assert result["plan"] == [("navigate", "wellness-diet")]
    assert not result["tools"]


@pytest.mark.parametrize(
    "text",
    [
        "Primero lo de comer y de ahí a entrenar",
        "Primero lo de comer y luego nos vamos a entrenar.",
        "Food first and then take me to workouts",
        "Abre Alimentación y ve a Ejercicio",
    ],
)
def test_only_correct_the_misclassified_first_step(text):
    result = plan(text, chain=True)
    assert result["plan"] == [("navigate", "wellness-diet"), ("navigate", "wellness-exercise")]
    assert not result["tools"]


@pytest.mark.parametrize(
    "text",
    [
        "Ya almorcé y luego a entrenar",
        "Primero registra mi comida y abre ejercicio",
        "Log lunch and open workouts",
    ],
)
def test_keep_real_meals(text):
    result = plan(text, chain=True)
    assert result["plan"] == [("capture", "record_meal"), ("navigate", "wellness-exercise")]
    assert result["tools"] == {"record_meal": {"meal_code": "alm"}}
