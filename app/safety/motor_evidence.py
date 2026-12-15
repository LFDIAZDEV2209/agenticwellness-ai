"""Solo campos cuantitativos del contrato Motor 365, sin guardar datos del turno."""

import json
from collections.abc import Sequence
from datetime import date, timedelta
from decimal import Decimal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

_SCOPES = {
    "get_patient_data": "summary",
    "get_my_progress": "progress",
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
    if scope == "progress" and any(
        source.get("capability") == "progress"
        and source.get("caseUse") == "Motor365 + device metrics"
        for source in _objects(result.get("sources"))
    ):
        motor = data.get("motor365")
        return motor if isinstance(motor, dict) else {}
    if scope == "nutrition_plan":
        # En la lectura ampliada conviven el plan anterior y el Motor.
        motor = data.get("motor365")
        return motor if isinstance(motor, dict) else {}
    if scope != "progress" and any(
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


def latest_checkin(data):
    entries = []
    for log in _objects(data.get("checkIns")):
        adherence = log.get("adherence")
        if type(adherence) not in (int, Decimal) or not 0 <= adherence <= 1:
            continue
        try:
            day = date.fromisoformat(log.get("date"))
            if day <= date.fromisoformat(data.get("todayLocalDate")):
                entries.append((day, adherence))
        except (ValueError, TypeError):
            continue
    if entries:
        day, adherence = max(entries)
        return {"date": day.isoformat(), "adherencePercent": adherence * 100}
    return None


def _activity(data):
    rewards = data.get("rewards")
    if isinstance(rewards, dict):
        yield "points", rewards.get("balance")
        yield "level", rewards.get("level")
    latest = latest_checkin(data)
    if latest:
        yield "adherence", latest["adherencePercent"]
    yield "day", data.get("day")
    if type(data.get("streak")) is int:
        yield "streak", data["streak"]
    try:
        today = date.fromisoformat(data.get("todayLocalDate"))
    except (TypeError, ValueError):
        return
    completed = {}
    for log in _objects(data.get("checkIns")):
        day = log.get("date")
        if isinstance(day, str):
            completed[day] = day not in completed and log.get("completedExercise") is True
    if today.toordinal() > 1 and completed.get((today - timedelta(days=1)).isoformat()):
        yield "exercise_yesterday", 1
    for offset in range(min(len(completed), today.toordinal())):
        if not completed.get((today - timedelta(days=offset)).isoformat()):
            break
        yield "exercise_run", offset + 1


def _quantities(data: dict, scope: str):
    if scope in {"progress", "day", "summary"}:
        yield from _activity(data)
    if scope in {"nutrition", "nutrition_plan", "day", "summary", "progress"}:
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
    if scope in {"exercise", "day", "summary", "progress"}:
        for day in _objects(data.get("week")):
            yield "minutes", day.get("minutes")
        exercise = data.get("exercise")
        if isinstance(exercise, dict):
            yield "minutes", exercise.get("minutes")
            for item in _objects(exercise.get("items")):
                yield "minutes", item.get("minutes")
                strength = item.get("strength")
                if isinstance(strength, dict):
                    sets, reps = strength.get("sets"), strength.get("reps")
                    if type(sets) is int and sets > 0:
                        yield "sets", sets
                    if type(reps) is int and reps > 0:
                        yield "reps", reps
                        if type(sets) is int and sets > 0:
                            yield f"reps_for_{sets}", reps


def _capture_values(message: ToolMessage):
    if message.status != "success" or not isinstance(message.content, str):
        return
    try:
        result = json.loads(message.content, parse_float=Decimal)
    except (ValueError, RecursionError, ArithmeticError):
        return
    if not isinstance(result, dict):
        return
    rows = []
    if (
        message.name in {"record_meal", "complete_exercise"}
        and result.get("status") == "proposed"
        and result.get("saved") is False
    ):
        rows = [result]
    elif message.name == "confirm_capture" and result.get("saved") is True:
        rows = [
            row
            for row in _objects(result.get("results"))
            if row.get("status") == "recorded" and row.get("receipt_id")
        ]
    for row in rows:
        data = row.get("data")
        if message.name == "complete_exercise" and row.get("tool") == message.name:
            protocol = data.get("protocol") if isinstance(data, dict) else None
            if isinstance(protocol, dict) and protocol.get("step") == "exercise":
                yield "reported_session_minutes", protocol.get("minutes")
            continue
        if row.get("tool") != "record_meal" or not isinstance(data, dict):
            continue
        program = data.get("program")
        meal = program.get("meal") if isinstance(program, dict) else None
        if isinstance(meal, dict):
            if message.name == "record_meal" and isinstance(message.artifact, dict):
                for proposal in _objects(message.artifact.get("proposals")):
                    for food in _objects(proposal.get("foods")):
                        yield f"food:{food.get('name')}", food.get("grams")
            yield "kcal", meal.get("calories")
            for macro in ("protein", "carbs", "fat", "fiber"):
                yield macro, meal.get(macro + "G")


def _reads(turn: Sequence[BaseMessage], *, captures=False):
    """Exige la llamada y su resultado en el mismo turno, también al reproducir voz."""
    reads = []
    calls = {}
    # En replay no se usa el índice del último turno del hilo: puede ser posterior.
    start = next(
        (i for i in range(len(turn) - 1, -1, -1) if isinstance(turn[i], HumanMessage)), None
    )
    if start is None:
        return reads
    for message in turn[start + 1 :]:
        if isinstance(message, AIMessage):
            if not message.tool_calls:
                return []
            calls = {call["id"]: call["name"] for call in message.tool_calls if call["id"]}
        elif isinstance(message, ToolMessage):
            name = calls.pop(message.tool_call_id, None)
            # Si el adaptador omite la llamada preparada, se conserva la pareja
            # marcada por el nodo local de ejecución, nunca desde el JSON del LLM.
            if name is None and not calls and not reads and message.tool_call_id:
                prepared = message.additional_kwargs.get("vita_prepared_read")
                if turn[start].id and prepared == {
                    "turn": turn[start].id,
                    "name": message.name,
                    "id": message.tool_call_id,
                }:
                    name = message.name
            if captures:
                if name == message.name and name in {
                    "record_meal",
                    "complete_exercise",
                    "close_day",
                    "confirm_capture",
                }:
                    reads.append((name, message))
                continue
            if name != message.name or name not in _SCOPES:
                continue
            scope = _SCOPES[name]
            reads.append((scope, _motor_data(message, scope)))
    return reads


def current_motor_read(turn: Sequence[BaseMessage]):
    reads = _reads(turn)
    return reads[0] if len(reads) == 1 else (None, {})


def motor_values(turn: Sequence[BaseMessage], *, captures=False) -> set[tuple[str, Decimal]]:
    values = set()
    for scope, data in _reads(turn, captures=captures):
        quantities = _capture_values(data) if captures else _quantities(data, scope)
        for unit, value in quantities:
            if type(value) not in (int, Decimal):
                continue
            number = Decimal(value)
            if number.is_finite() and (
                number > 0 or (unit in {"streak", "points", "adherence"} and number == 0)
            ):
                values.add((unit, number))
    return values


def pending_day_summary(text, turn):
    """A declaration is evidence only for the exact unsigned summary awaiting confirmation."""
    from app.vita.actions import capture_confirmation
    from app.vita.routing import normalize

    reads = _reads(turn, captures=True)
    if not reads or reads[-1][0] != "close_day" or reads[-1][1] is not turn[-1]:
        return False
    return any(
        text == normalize(summary)
        for language in ("es", "en")
        if (summary := capture_confirmation(turn, language))
    )
