"""Proyección para el modelo. La evidencia original del turno queda intacta."""

import json
import re
from decimal import Decimal

from langchain_core.messages import ToolMessage

from app.safety.motor_evidence import latest_checkin
from app.vita.routing import normalize, water_target_query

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


def plan_reason_reply(data, topic, language):
    """Use the localized explanation verbatim. Do not infer causes from check-ins."""
    en = language == "en"
    if not data:
        return (
            "I couldn't load today's plan. Shall we try again?"
            if en
            else "No pude consultar tu plan de hoy. ¿Lo intentamos de nuevo?"
        )
    terms = {
        "nutrition": r"menu|cena|comida|alimentos?|dinner|food|meals?",
        "exercise": r"ejercicios?|entrenamiento|sesion|workouts?|exercise|training|session",
    }
    selected = []
    for row in _rows(data.get("why")):
        reason = row.get("en" if en else "es")
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 280:
            continue
        if topic != "day" and not re.search(rf"\b(?:{terms[topic]})\b", normalize(reason)):
            continue
        if reason.strip() not in selected:
            selected.append(reason.strip())
        if len(selected) == 2:
            break
    if selected:
        return " ".join(selected)
    return (
        "Today's plan doesn't give a reason for that change. Shall we review it together?"
        if en
        else "Tu plan de hoy no indica el motivo de ese cambio. ¿Lo repasamos juntos?"
    )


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
    return reply + (
        " Would you like to record the symptom?"
        if language == "en"
        else " ¿Quieres registrar el síntoma?"
    )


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


def _catalog_text(value, language):
    label = value.get(language) if isinstance(value, dict) else value
    if isinstance(label, str) and re.fullmatch(r"[\w /(),.'%-]{1,100}", label):
        return label.strip()
    return None


def _positive(value):
    return type(value) in (int, Decimal) and 0 < value <= 100000


def direct_motor_reply(question, scope, data, language, *, voice=False):
    """Only literal lookups from this turn. Explanations and comparisons stay generative."""
    q = normalize(question).strip(" ¿?¡!.")
    en = language == "en"
    lang = "en" if en else "es"
    if scope == "nutrition" and water_target_query(question):
        nutrition = data.get("nutrition")
        water = nutrition.get("waterMl") if isinstance(nutrition, dict) else None
        if type(water) is int and water > 0:
            return (
                f"Your water goal for today is {water} ml."
                if en
                else f"Tu meta de agua para hoy es de {water} ml."
            )
        return (
            "I can't see a water goal in today's plan."
            if en
            else "No veo una meta de agua en tu plan de hoy."
        )
    if scope == "exercise" and re.fullmatch(
        r"(?:(?:que|cual es mi|dime mi) (?:ejercicio|rutina(?: de ejercicio)?|entrenamiento)"
        r"(?: tengo| me toca)?|"
        r"mi (?:rutina|entreno|ejercicio))(?: para)?(?: hoy| de hoy)?|"
        r"(?:what(?: is|'s) my |my )(?:workout|exercise|training)(?: for)?(?: today)?",
        q,
    ):
        session = data.get("exercise")
        if isinstance(session, dict):
            title = _catalog_text(session.get("name"), lang)
            minutes = session.get("minutes")
            if title and _positive(minutes):
                intro = (
                    f"Today you have {title}. The session lasts {minutes} minutes."
                    if en
                    else f"Hoy te toca {title}. La sesión dura {minutes} minutos."
                )
                if voice or not re.search(r"\b(?:rutina|routine|workout)\b", q):
                    return intro
                lines = [intro]
                for item in _rows(session.get("items")):
                    guide = item.get("guide")
                    local = guide.get(lang) if isinstance(guide, dict) else None
                    name = _catalog_text(local.get("n"), lang) if isinstance(local, dict) else None
                    if not name or not _positive(item.get("minutes")):
                        return intro
                    detail = f"{name}: {item['minutes']} min"
                    strength = item.get("strength")
                    if isinstance(strength, dict):
                        sets, reps = strength.get("sets"), strength.get("reps")
                        if _positive(sets) and _positive(reps):
                            detail += (
                                f", {sets} sets of {reps} reps"
                                if en
                                else f", {sets} series de {reps} repeticiones"
                            )
                    lines.append(detail + ".")
                return "\n".join(lines)
    if scope != "nutrition":
        return None
    daily = re.fullmatch(
        r"(?:(?:cual es|muestrame) )?mi plan nutricional(?:(?: de| para)? hoy)?|"
        r"(?:(?:what is|show me) )?my nutrition(?:al)? plan(?: today| for today)?",
        q,
    )
    slot = next(
        (
            key
            for key, pattern in _MENUS.items()
            if re.fullmatch(
                r"(?:que me toca(?: comer)?(?: en(?: el| la)?| de| para)? |y (?:el|la) |"
                r"que tengo en el menu del? |what do i have for (?:my )?)?"
                rf"(?:{pattern})(?: de hoy| hoy| today)?"
                r"(?:[?.,] dime los alimentos y las porciones(?: en gramos)?)?",
                q,
            )
        ),
        None,
    )
    if not daily and not slot:
        return None
    lines = []
    if daily:
        targets = data.get("nutrition")
        if not isinstance(targets, dict) or not _positive(targets.get("kcal")):
            return None
        kcal = targets["kcal"]
        lines.append(
            f"Your plan for today includes {kcal} kcal."
            if en
            else f"Tu plan de hoy incluye {kcal} kcal."
        )
        macros = []
        for key, es, english in (
            ("proteinG", "proteína", "protein"),
            ("carbsG", "carbohidratos", "carbs"),
            ("fatG", "grasa", "fat"),
            ("fiberG", "fibra", "fiber"),
        ):
            value = targets.get(key)
            if _positive(value):
                macros.append(f"{value} g of {english}" if en else f"{value} g de {es}")
        if macros:
            lines.append(", ".join(macros) + ".")
        water = targets.get("waterMl")
        if _positive(water):
            lines.append(
                f"Your water goal is {water} ml." if en else f"Tu meta de agua es de {water} ml."
            )
        if voice:
            lines.append(
                "Which meal would you like to hear about?"
                if en
                else "¿Qué comida quieres que repasemos?"
            )
            return " ".join(lines)
        lines.append(
            "Here's one option for each meal." if en else "Te cuento una opción para cada comida."
        )
    meals = _rows(data.get("meals"))
    if slot:
        meals = [m for m in meals if m.get("id") == slot]
    if not meals:
        return None
    for meal in meals:
        title = _catalog_text(meal.get("name"), lang)
        options = _rows(meal.get("options"))
        if not title or not options or not (items := _rows(options[0].get("items"))):
            return None
        portions = []
        for item in items:
            food = _catalog_text(item.get("name"), lang)
            grams = item.get("grams")
            if not food or not _positive(grams):
                return None
            portions.append(f"{food} ({grams} g)")
        lead = ("One option for " if en else "Una opción para tu ") if slot else ""
        lines.append(lead + title + " — " + ", ".join(portions) + ".")
    return "\n".join(lines)
