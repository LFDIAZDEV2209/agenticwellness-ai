"""Proyección para el modelo. La evidencia original del turno queda intacta."""

import json
import re
from decimal import Decimal

from langchain_core.messages import ToolMessage

from app.safety.motor_evidence import latest_checkin
from app.vita.routing import normalize

_MENUS = {
    "breakfast": r"desayun\w*|breakfast",
    "lunch": r"almuerz\w*|almorzar|lunch",
    "snack": r"merienda|merendar|snack",
    "dinner": r"cena\w*|ceno|dinner",
}

MOTOR_POLICY = """Use only this turn's Motor365 result. Respond warmly in the user's language,
like a helpful conversation, not a data dump. Lead with the answer. Never invent, prescribe,
suggest substitutions or change targets. For today's nutrition plan give the daily targets
and a menu by meal. For one meal give one complete option with each exact portion,
keeping the returned foodLabel in the requested language beside its grams. Never mix
options. Do not round or calculate totals. For progress include the points balance,
level, streak and latest check-in adherence percent when available. If missing, say so
briefly. Never calculate points to the next level or infer adherence from activity.
Use digits for the current streak, including 0 days. A streak of zero does not mean no activity.
Do not infer consecutive workouts.
For a streak question focus on the current streak. For exercise distinguish today's
scheduled session and its duration from any completed activities."""

RETRY_POLICY = """The previous draft did not pass numeric verification. Answer again
from this turn's tool data alone. Use the exact food names, digits and units,
omit uncertain figures, and do not add targets, changes or extra instructions.
For progress, use just the current program day, rewards.balance in points, rewards.level,
and latestCheckIn.adherencePercent if present. Avoid claims about completed workouts.
Only mention streak as the exact digit count in days, including zero."""


def headache_reply(data, language):
    # El objetivo diario no es una pauta para el síntoma.
    nutrition = data.get("nutrition")
    water = nutrition.get("waterMl") if isinstance(nutrition, dict) else None
    has_target = type(water) is int and water > 0
    if language == "en":
        reply = "I'm sorry your head hurts. Please talk to your care team about the pain."
        if has_target:
            reply += f" Your plan lists a daily water target of {water} ml."
    else:
        reply = "Siento que te duela la cabeza. Coméntale el dolor a tu profesional de salud."
        if has_target:
            reply += f" En tu plan, la meta diaria de agua es de {water} ml."
    return reply


def _rows(rows):
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _label(value):
    # Solo etiquetas bilingües del catálogo autorizado. AWA-158 sigue filtrando
    # cada texto y cualquier campo de identidad fuera de estas rutas.
    if isinstance(value, dict):
        return {k: value[k] for k in ("es", "en") if isinstance(value.get(k), str)}
    return value if isinstance(value, str) else None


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
        view = {k: meal[k] for k in ("id", "targetKcal") if k in meal}
        view["mealLabel"] = _label(meal.get("name"))
        view["optionCount"] = len(options)
        view["options"] = [
            {
                "items": [
                    {"foodLabel": _label(i.get("name")), "grams": i.get("grams")}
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
    if scope not in {"nutrition", "progress", "exercise"}:
        return history
    compact = {}
    if scope == "nutrition":
        compact = _menu(data, normalize(question))
    elif scope == "exercise":
        compact = dict(data)
        if isinstance(data.get("exercise"), dict):
            session = dict(data["exercise"])
            session["sessionLabel"] = _label(session.pop("name", None))
            compact["exercise"] = session
    else:
        compact = {k: data[k] for k in ("day", "todayLocalDate", "streak") if k in data}
        rewards = data.get("rewards")
        if isinstance(rewards, dict):
            compact["rewards"] = {k: rewards[k] for k in ("balance", "level") if k in rewards}
        latest = latest_checkin(data)
        if latest:
            compact["latestCheckIn"] = latest
        # Los registros no consecutivos del histórico no son la racha actual.
        if re.search(r"\b(?:ejercicio|entrenamiento|exercise|workouts?)\b", normalize(question)):
            compact["checkIns"] = [
                {k: row[k] for k in ("date", "completedExercise") if k in row}
                for row in _rows(data.get("checkIns"))[-7:]
            ]
    # Mantener el sobre HTTP, sin mezclar datos de dispositivos con el Motor.
    messages = []
    for message in history:
        if isinstance(message, ToolMessage) and message.name == f"get_my_{scope}":
            envelope = json.loads(message.content)
            if scope == "progress" and re.search(
                r"\b(?:pasos|steps|dispositivo|device)\b", normalize(question)
            ):
                original = envelope["data"]
                original["motor365"] = compact
            else:
                envelope["data"] = {"motor365": compact} if scope == "progress" else compact
            content = json.dumps(
                envelope,
                ensure_ascii=False,
                separators=(",", ":"),
                default=lambda v: float(v) if isinstance(v, Decimal) else str(v),
            )
            message = message.model_copy(update={"content": content})
        messages.append(message)
    return messages
