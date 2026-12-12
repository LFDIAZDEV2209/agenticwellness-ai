"""Proyección para el modelo. La evidencia original del turno queda intacta."""

import json
import re
from decimal import Decimal

from langchain_core.messages import ToolMessage

from app.safety.motor_evidence import latest_checkin
from app.vita.routing import normalize

_MENUS = {
    "breakfast": r"desayun\w*|breakfast",
    "lunch": r"almuerz\w*|lunch",
    "snack": r"merienda|snack",
    "dinner": r"cena\w*|dinner",
}

MOTOR_POLICY = """Use only this turn's Motor365 result. Respond warmly in the user's language,
like a helpful conversation, not a data dump. Lead with the answer. Never invent, prescribe,
suggest substitutions or change targets. For today's nutrition plan give the daily targets
and a menu by meal. For one meal give one complete option with each exact portion,
keeping the returned food name next to its amount, e.g. name (number g). Never mix
options. Do not round or calculate totals. For progress include the points balance,
level, streak and latest check-in adherence percent when available. If missing, say so
briefly. A streak of zero does not mean no activity. Do not infer consecutive workouts.
For a streak question focus on the current streak. For exercise distinguish today's
scheduled session and its duration from any completed activities."""

RETRY_POLICY = """The previous draft did not pass numeric verification. Answer again
from this turn's tool data alone. Use the exact food names, digits and units,
omit uncertain figures, and do not add targets, changes or extra instructions."""


def _rows(rows):
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _menu(data, question):
    # Un menú diario completo puede sobrepasar el presupuesto antes del almuerzo.
    # Elegir una opción por comida, o dar las opciones del tiempo solicitado.
    requested = {
        key for key, pattern in _MENUS.items() if re.search(rf"\b(?:{pattern})\b", question)
    }
    rows = _rows(data.get("meals"))
    meals = [m for m in rows if m.get("id") in requested] or rows
    result = []
    for meal in meals:
        options = _rows(meal.get("options"))
        if not options:
            continue
        view = {k: meal[k] for k in ("name", "id", "targetKcal") if k in meal}
        view["optionCount"] = len(options)
        view["options"] = [
            {
                "items": [
                    {k: i[k] for k in ("name", "grams") if k in i}
                    for i in _rows(option.get("items"))
                ],
                "totals": option.get("totals"),
            }
            for option in options[: 6 if len(meals) == 1 else 1]
        ]
        result.append(view)
    return {"nutrition": data.get("nutrition"), "meals": result}


def motor_context(history, question, scope, data):
    """Recorta antes del límite del prompt y nunca modifica el checkpoint."""
    if scope not in {"nutrition", "progress"}:
        return history
    compact = {}
    if scope == "nutrition":
        compact = _menu(data, normalize(question))
    else:
        compact = {k: data[k] for k in ("day", "todayLocalDate", "streak", "rewards") if k in data}
        latest = latest_checkin(data)
        if latest:
            compact["latestCheckIn"] = latest
        compact["checkIns"] = [
            {k: row[k] for k in ("date", "completedExercise") if k in row}
            for row in _rows(data.get("checkIns"))[-7:]
        ]
    # Mantener el sobre HTTP, sin mezclar datos de dispositivos con el Motor.
    messages = []
    for message in history:
        if isinstance(message, ToolMessage) and message.name == f"get_my_{scope}":
            envelope = json.loads(message.content)
            if scope == "progress":
                original = envelope["data"]
                original["motor365"] = compact
            else:
                envelope["data"] = compact
            content = json.dumps(
                envelope,
                ensure_ascii=False,
                separators=(",", ":"),
                default=lambda v: float(v) if isinstance(v, Decimal) else str(v),
            )
            message = message.model_copy(update={"content": content})
        messages.append(message)
    return messages
