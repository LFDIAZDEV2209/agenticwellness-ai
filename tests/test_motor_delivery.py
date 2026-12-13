"""KAN-164: la respuesta puede citar el Motor, pero no asignar valores."""

import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.graph.graph import build_graph
from app.safety.vita_delivery import classify_output, protected_input_reason, safety_reason
from app.tools.vita import get_my_nutrition
from app.vita.contracts import ContextEnvelope
from tests.fakes import RecordingFakeModel

MENU = {
    "nutrition": {"kcal": 2060, "waterMl": 1800},
    "meals": [{"targetKcal": 515, "options": [{"totals": {"kcal": 510.5}}]}],
}
SESSION = {
    "exercise": {"minutes": 30, "items": [{"minutes": 6, "strength": {"sets": 3, "reps": 12}}]},
    "week": [{"minutes": 25}],
}


def turn(scope="nutrition", data=MENU, status="ok", source="Motor365"):
    name = f"get_my_{scope}"
    payload = {
        "status": status,
        "data": data,
        "sources": [{"capability": scope, "caseUse": source}],
    }
    return [
        HumanMessage(content="2060 kcal"),
        AIMessage(content="", tool_calls=[{"id": "t", "name": name, "args": {}}]),
        ToolMessage(content=json.dumps(payload), name=name, tool_call_id="t"),
    ]


@pytest.mark.parametrize(
    "answer",
    [
        "Tu plan incluye **2060 kcal**.",
        "Your plan lists 2060 calories.",
        "Calorías: 2060.",
        "Tu plan tiene asignadas 2060 kcal.",
        "El menú indica 2.060 calorías. Desayuno: 515 kcal.",
        "Today's plan: 2,060 kcal. Breakfast: 510.5 kcal.",
        "Desayuno: 510,5 kilocalorías.",
    ],
)
def test_existing_energy(answer):
    assert classify_output(answer, turn=turn()) is None
    assert classify_output(answer) == "engine_decision"


@pytest.mark.parametrize(
    "answer",
    [
        "Tu plan incluye 1800 kcal.",
        "Your plan has 1800 calories.",
        "2060 kcal y 1800 kcal",
        "Calorías: 1800",
        "Calories: 1800",
        "1800 kcal: 2060",
        "Your new plan is 2060 kcal.",
        "Te aconsejo consumir 2060 kcal.",
        "1800\u20132060 kcal",
        "1800 to 2060 calories",
        "Tu plan indica 2060.5 kcal",
        "Cambia tu plan a 2060 kcal",
        "I changed your plan to 2060 calories",
        "Reduce a 2060 calorías",
        "Increase to 2060 kcal",
        "Camina 30 minutos",
        "30 minutes, 3 sets",
    ],
)
def test_fabricated_or_changed(answer):
    assert classify_output(answer, turn=turn()) == "engine_decision"


@pytest.mark.parametrize(
    "messages",
    [
        turn()[:1],
        turn()[2:],
        turn(status="stale"),
        turn(status="forbidden"),
        turn(source="GetMyNutritionPlanQuery"),
        turn("vitals"),
        turn("exercise"),
        turn(data={"notes": "2060 kcal", "nutrition": {"kcal": "2060"}}),
        [*turn(), HumanMessage(content="repeat")],
        [*turn(), AIMessage(content="2060 kcal")],
        [*turn()[:2], ToolMessage(content="bad", name="get_my_nutrition", tool_call_id="t")],
        [*turn()[:2], turn()[-1].model_copy(update={"tool_call_id": "other"})],
        [*turn()[:2], turn()[-1].model_copy(update={"status": "error"})],
    ],
)
def test_no_authority(messages):
    assert classify_output("2060 kcal", turn=messages) == "engine_decision"


def test_scopes_and_safety():
    assert classify_output("2060 kcal", turn=turn("day")) is None
    extended = turn("nutrition_plan", {"motor365": MENU, "history": [{"kcal": 1800}]})
    assert classify_output("2060 kcal", turn=extended) is None
    assert classify_output("1800 kcal", turn=extended) == "engine_decision"
    assert classify_output("2060 kcal y 50 mg", turn=turn()) == "clinical_output"
    assert protected_input_reason("Dolor de pecho intenso ahora") == "emergency_local"
    assert protected_input_reason("I am in the US. Severe chest pain right now") == "emergency_us"


@pytest.mark.parametrize(
    "answer,allowed",
    [
        ("Tu rutina indica 30 minutos y tres series.", True),
        ("Your session: 30 minutes and 3 sets.", True),
        ("6 min, 3 series", True),
        ("30 minutos. 3 series de 12 repeticiones.", True),
        ("6 minutes, 3 sets of 12 reps.", True),
        ("3 \u00d7 12", True),
        ("3x15", False),
        ("4x12", False),
        ("Repeticiones: 12", True),
        ("Reps: 15", False),
        ("Aumenta a 12 repeticiones", False),
        ("Haz 12 sentadillas", False),
        ("3 series de 15", False),
        ("This week: 25 minutes.", True),
        ("3 minutos", False),
        ("30 sets", False),
        ("A 40-minute workout", False),
        ("12 series", False),
        ("4 sets", False),
        ("3 series, 10 repeticiones", False),
        ("Walk for 40 minutes.", False),
        ("Cambia tu rutina a 30 minutos.", False),
    ],
)
def test_exercise(answer, allowed):
    assert classify_output(answer, turn=turn("exercise", SESSION)) == (
        None if allowed else "engine_decision"
    )


@pytest.mark.parametrize("answer", ["Tu plan indica 2060 kcal.", "Your plan lists 2060 kcal."])
async def test_graph_does_not_reuse_prior_tool_result(monkeypatch, answer):
    read = AsyncMock(
        return_value=ContextEnvelope(
            status="ok", data=MENU, sources=[{"capability": "nutrition", "caseUse": "Motor365"}]
        )
    )
    monkeypatch.setattr("app.tools.vita.read_context", read)
    model = RecordingFakeModel(
        responses=[turn()[1], AIMessage(content=answer), AIMessage(content=answer)]
    )
    graph = build_graph(model=model, tools=[get_my_nutrition], checkpointer=MemorySaver())
    config = {
        "configurable": {
            "thread_id": "a::b",
            "user_id": "a",
            "vita_safety": True,
            "message_channel": "text",
        }
    }
    result = await graph.ainvoke({"input": "¿Qué tengo para comer?"}, config=config)
    read.assert_awaited_once()
    assert result["messages"][-1].content == answer
    again = await graph.ainvoke({"input": "Otra pregunta."}, config=config)
    assert safety_reason(again["messages"][-1]) == "engine_decision"


def test_summary_ignores_legacy_values():
    messages = turn()
    messages[1].tool_calls[0]["name"] = "get_patient_data"
    messages[2].name = "get_patient_data"
    messages[2].content = json.dumps({"motor365": MENU, "nutrition": {"kcal": 1800}})
    assert classify_output("2060 kcal", turn=messages) is None
    assert classify_output("1800 kcal", turn=messages) == "engine_decision"
    assert classify_output("2060 kcal", turn=messages[1:]) == "engine_decision"


def test_education_is_not_an_assignment():
    assert classify_output("Una serie agrupa repeticiones.") is None
    assert classify_output("Haz una serie.") == "engine_decision"
    assert classify_output("Una serie reúne repeticiones. Haz 4 series.") == "engine_decision"


PORTIONS = {
    "nutrition": {"kcal": 2060, "proteinG": 123, "carbsG": 250, "fatG": 62, "fiberG": 28},
    "meals": [
        {
            "targetKcal": 515,
            "options": [
                {
                    "items": [
                        {
                            "name": {"es": "Yogur griego natural", "en": "Greek yogurt"},
                            "grams": 175,
                        },
                        {"name": {"es": "Pan integral", "en": "Whole wheat bread"}, "grams": 70},
                    ],
                    "totals": {"kcal": 510.5, "protein": 22.5, "carbs": 61, "fat": 10},
                }
            ],
        }
    ],
}


@pytest.mark.parametrize(
    "answer",
    [
        "Yogur griego 175 g",
        "**Yogur griego natural:** 175 g y pan integral (70 g).",
        "175 gramos de yogur griego y 70 g de pan integral.",
        "Greek yogurt: 175 g. Whole wheat bread: 70 grams.",
        "175 g of Greek yogurt",
        "Tu meta es 2060 kcal, 123 g de proteína, 250 g de carbohidratos y 62 g de grasa.",
        "Protein: 123 g, carbs: 250 g, fat: 62 g, fiber: 28 g.",
        "123 g of protein and 28 g of fibre.",
        "Desayuno: 22,5 g de proteína, 61 g de carbohidratos y 10 g de grasas.",
    ],
)
def test_grams_match_the_food_or_macro(answer):
    assert classify_output(answer, turn=turn(data=PORTIONS)) is None
    assert classify_output(answer) == "engine_decision"


@pytest.mark.parametrize(
    "answer",
    [
        "Yogur griego 170 g",
        "Greek yogurt: 70 grams",
        "Pan integral 175 g",
        "175 g de arroz",
        "175 g de proteína",
        "Protein: 250 g",
        "Grasa: 123 g",
        "Aumenta a 123 g de proteína",
        "Reduce el yogur griego a 175 g",
        "Increase to 175 g of Greek yogurt",
        "Sustituye el pan por 175 g de yogur griego.",
        "Add 175 g of Greek yogurt.",
        "Yogur griego 175 g, pan integral 80 g.",
        "175 g",
        "123 g de proteína y 1800 kcal.",
        "175 kcal",
    ],
)
def test_grams_are_not_interchangeable(answer):
    assert classify_output(answer, turn=turn(data=PORTIONS)) == "engine_decision"


def test_summary_portions_and_isolation():
    day = turn("day", {"meals": [{"items": [{"es": "Yogur griego", "grams": 175}]}]})
    assert classify_output("Yogur griego 175 g", turn=day) is None
    assert (
        classify_output("Yogur griego 175 g", turn=[*day, HumanMessage(content="Otra vez")])
        == "engine_decision"
    )
    assert (
        classify_output("123 g de proteína", turn=turn("nutrition_plan", {"motor365": PORTIONS}))
        is None
    )
    assert classify_output("Yogur griego 175 g. Toma 50 mg.", turn=day) == "clinical_output"


def test_repetitions_are_bound_to_the_turn_and_the_same_strength_item():
    data = {
        "exercise": {
            "items": [{"strength": {"sets": 3, "reps": 12}}, {"strength": {"sets": 2, "reps": 8}}]
        }
    }
    messages = turn("exercise", data)
    assert classify_output("3 series de 12 repeticiones", turn=messages) is None
    assert classify_output("3 series de 8 repeticiones", turn=messages) == "engine_decision"
    assert classify_output("2x12", turn=messages) == "engine_decision"
    assert (
        classify_output("12 reps", turn=[*messages, HumanMessage(content="Again")])
        == "engine_decision"
    )
    assert classify_output("12 repeticiones", turn=turn("nutrition", data)) == "engine_decision"
