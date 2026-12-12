"""Solo campos cuantitativos del contrato Motor 365, sin guardar datos del turno."""

import json
from collections.abc import Sequence
from decimal import Decimal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

_SCOPES = {
    "get_patient_data": "summary",
    "get_my_day": "day",
    "get_my_nutrition": "nutrition",
    "get_my_exercise": "exercise",
    "get_my_nutrition_plan": "nutrition_plan",
}


def _objects(value):
    if isinstance(value, list):
        yield from (item for item in value if isinstance(item, dict))


def _motor_data(message: ToolMessage, scope: str) -> dict:
    if message.status != "success" or not isinstance(message.content, str):
        return {}
    try:
        result = json.loads(message.content, parse_float=Decimal)
    except (ValueError, RecursionError, ArithmeticError):
        return {}
    if not isinstance(result, dict):
        return {}
    if scope == "summary":
        # patient-context no usa el envelope de las lecturas selectivas.
        motor = result.get("motor365")
        return motor if isinstance(motor, dict) and "status" not in result else {}
    if result.get("status") != "ok":
        return {}
    data = result.get("data")
    if not isinstance(data, dict):
        return {}
    if scope == "nutrition_plan":
        # En la lectura ampliada conviven el plan anterior y el Motor.
        motor = data.get("motor365")
        return motor if isinstance(motor, dict) else {}
    if any(
        source.get("capability") == scope and source.get("caseUse") == "Motor365"
        for source in _objects(result.get("sources"))
    ):
        return data
    return {}


def _portions(items):
    for item in _objects(items):
        # El resumen del día aplana name.es; el menú completo conserva ambos idiomas.
        name = item.get("name")
        if isinstance(name, dict):
            labels = (name.get("es"), name.get("en"))
        else:
            labels = (item.get("es"), name)
        for label in labels:
            if isinstance(label, str) and label.strip():
                yield f"food:{label}", item.get("grams")


def _quantities(data: dict, scope: str):
    if scope in {"nutrition", "nutrition_plan", "day", "summary"}:
        targets = data.get("nutrition")
        if isinstance(targets, dict):
            yield "kcal", targets.get("kcal")
            for macro in ("protein", "carbs", "fat", "fiber"):
                yield macro, targets.get(macro + "G")
        for meal in _objects(data.get("meals")):
            yield "kcal", meal.get("targetKcal")
            yield from _portions(meal.get("items"))
            for option in _objects(meal.get("options")):
                yield from _portions(option.get("items"))
                totals = option.get("totals")
                if isinstance(totals, dict):
                    for key in ("kcal", "protein", "carbs", "fat"):
                        yield key, totals.get(key)
    if scope in {"exercise", "day", "summary"}:
        for day in _objects(data.get("week")):
            yield "minutes", day.get("minutes")
        exercise = data.get("exercise")
        if isinstance(exercise, dict):
            yield "minutes", exercise.get("minutes")
            for item in _objects(exercise.get("items")):
                yield "minutes", item.get("minutes")
                strength = item.get("strength")
                if isinstance(strength, dict):
                    yield "sets", strength.get("sets")


def motor_values(turn: Sequence[BaseMessage]) -> set[tuple[str, Decimal]]:
    """Exige la llamada y su resultado en el mismo turno, también al reproducir voz."""
    values = set()
    calls = {}
    # En replay no se usa el índice del último turno del hilo: puede ser posterior.
    start = next(
        (i for i in range(len(turn) - 1, -1, -1) if isinstance(turn[i], HumanMessage)), None
    )
    if start is None:
        return values
    for message in turn[start + 1 :]:
        if isinstance(message, AIMessage):
            if not message.tool_calls:
                return set()
            calls = {call["id"]: call["name"] for call in message.tool_calls if call["id"]}
        elif isinstance(message, ToolMessage):
            name = calls.pop(message.tool_call_id, None)
            if name != message.name or name not in _SCOPES:
                continue
            scope = _SCOPES[name]
            for unit, value in _quantities(_motor_data(message, scope), scope):
                if type(value) not in (int, Decimal):
                    continue
                number = Decimal(value)
                if number.is_finite() and number > 0:
                    values.add((unit, number))
    return values
