"""Respuestas breves para consultas directas sobre el Motor del turno."""

import re
from decimal import Decimal

from app.safety.motor_evidence import current_motor_read
from app.vita.routing import normalize

_MEALS = {"breakfast": "desayuno", "lunch": "almuerzo", "snack": "merienda", "dinner": "cena"}


def _number(value):
    return type(value) in (int, Decimal) and value > 0


def _meal(data, key, en):
    meals = data.get("meals")
    if not isinstance(meals, list):
        return None
    for meal in meals:
        if not isinstance(meal, dict) or meal.get("id") != key:
            continue
        options = meal.get("options")
        if not isinstance(options, list) or not options or not isinstance(options[0], dict):
            return None
        portions = []
        items = options[0].get("items")
        if not isinstance(items, list):
            return None
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("name"), dict):
                return None
            name = item["name"].get("en" if en else "es")
            grams = item.get("grams")
            if not isinstance(name, str) or not name.strip() or not _number(grams):
                return None
            portions.append(f"{name}: {grams} g")
        if portions:
            intro = f"First {key} option" if en else "Primera opción de " + _MEALS[key]
            return intro + ": " + ", ".join(portions) + "."
    return None


def _nutrition(data, en):
    targets = data.get("nutrition")
    if not isinstance(targets, dict) or not _number(targets.get("kcal")):
        return None
    intro = "Your plan today" if en else "Tu plan de hoy"
    parts = [f"{targets['kcal']} kcal"]
    for key, es in (
        ("protein", "proteína"),
        ("carbs", "carbohidratos"),
        ("fat", "grasa"),
        ("fiber", "fibra"),
    ):
        value = targets.get(key + "G")
        if _number(value):
            parts.append(f"{key if en else es}: {value} g")
    return intro + ": " + ", ".join(parts) + "."


def motor_reply(utterance, turn, language):
    """No hay nueva decisión del modelo ni segunda lectura. Se valida también la salida."""
    question = normalize(utterance).strip("¿?¡! .,;")
    en = language == "en"
    scope, data = current_motor_read(turn)
    if not data:
        return None
    if scope == "progress" and re.fullmatch(
        r"(?:como (?:va|esta) mi progreso|(?:muestra|dime|muestrame) mi progreso|"
        r"how(?:'s| is) my progress|show me my progress)(?: hoy| today)?",
        question,
    ):
        day, streak = data.get("day"), data.get("streak")
        if type(day) is int and day > 0 and type(streak) is int and streak >= 0:
            if en:
                return f"You're on day {day} of your plan. Your current streak is {streak} " + (
                    "day." if streak == 1 else "days."
                )
            return f"Vas por el día {day} del plan. Tu racha actual es de {streak} " + (
                "día." if streak == 1 else "días."
            )
    if scope != "nutrition":
        return None
    if re.fullmatch(
        r"(?:(?:cual es|dime|muestrame) mi plan "
        r"(?:nutricional|de nutricion|de alimentacion)(?: de hoy| hoy)?|"
        r"(?:what is|what's|show me) my (?:nutrition|meal) plan(?: for today| today)?)",
        question,
    ):
        return _nutrition(data, en)
    for key, label in _MEALS.items():
        if re.fullmatch(
            rf"(?:(?:que (?:me toca|tengo|hay) (?:en |para |de )?(?:el |mi )?(?:menu del )?{label}"
            rf"(?: de hoy| hoy)?(?: segun mi plan)?|(?:dime|muestrame) mi {label})"
            r"(?:[?. ,]+(?:dime )?(?:los alimentos y )?(?:las )?porciones(?: en gramos)?)?|"
            rf"(?:what(?:'s| is| do i have) for (?:my )?{key}(?: today)?|"
            rf"what are my {key} (?:foods and )?portions(?: in grams)?(?: today)?))",
            question,
        ):
            return _meal(data, key, en)
    return None
