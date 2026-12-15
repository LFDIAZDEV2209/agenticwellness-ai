"""Lecturas que se responden con frases propias: qué comió la persona y sus avisos sin leer.

El modelo no redacta ni interpreta estos datos. Lo que escribieron otras personas no se lee.
"""

import re
from datetime import timedelta

from app.safety.vita_delivery import classify_output
from app.vita.client import read_record
from app.vita.contracts import NoticesRecord, NutritionRecord
from app.vita.routing import normalize

_MEALS = {
    "des": ("desayuno", "breakfast"),
    "alm": ("almuerzo", "lunch"),
    "mer": ("merienda", "snack"),
    "cen": ("cena", "dinner"),
}
_VERBS = {"des": "desayune", "alm": "almorce", "mer": "merende|meriende", "cen": "cene"}
_DAYS = {
    "hoy": 0, "today": 0, "ayer": 1, "yesterday": 1, "anteayer": 2, "antier": 2, "antes de ayer": 2,
}
_DAY = "|".join(sorted(_DAYS, key=len, reverse=True))
_WHICH = "|".join(
    [rf"(?P<{code}_verb>{verb})" for code, verb in _VERBS.items()] + ["comi"]
)
_MOMENT_ES = "|".join(f"(?P<{code}_es>{names[0]})" for code, names in _MEALS.items())
_MOMENT_EN = "|".join(f"(?P<{code}_en>{names[1]})" for code, names in _MEALS.items())
_LEAD = r"(?:vita )?(?:(?:oye|hey|por favor|please) )?(?:(?:dime|recuerdame|tell me) )?"
_EATEN_ES = re.compile(
    _LEAD + rf"(?:y )?(?:(?P<day_a>{_DAY}) )?(?:que|que fue lo que|lo que) (?:{_WHICH})"
    rf"(?: (?:de|en el|en la|para el|para la|al) (?:{_MOMENT_ES}))?"
    rf"(?: (?:el dia de )?(?P<day_b>{_DAY}))?"
)
_EATEN_EN = re.compile(
    _LEAD + r"(?:and )?what (?:did i|i) (?P<verb>eat|ate|have|had)"
    rf"(?: (?:for|at) (?:{_MOMENT_EN}))?(?: (?P<day_b>{_DAY}))?"
)
# Un nombre corriente. Sin marcado, direcciones ni frases largas.
_NAME = re.compile(r"[^\W_][\w ()%,.'-]{0,47}")
_TITLE = re.compile(r"[¡¿]?[^\W_][\w ()%,.:'¡!¿?-]{0,79}")
_KINDS = (
    ("chat_", "un mensaje nuevo", "a new message"),
    ("community_", "una novedad de Comunidad", "a Community update"),
    ("club_", "una novedad de tus clubes", "a club update"),
    ("appointment_", "un aviso de una cita", "an appointment notice"),
    ("nutrition_", "un aviso de alimentación", "a nutrition notice"),
    ("hydration_", "un aviso de hidratación", "a hydration notice"),
    ("medication_", "un aviso de medicamentos", "a medication notice"),
    ("health_test", "un cuestionario pendiente", "a pending questionnaire"),
    ("streak_", "un aviso de tu racha", "a streak notice"),
    ("achievement_", "un logro", "an achievement"),
)


def eaten_question(text: str) -> tuple[int, str] | None:
    """Días atrás y comida («» para todas). None si la frase pide otra cosa."""
    spoken = " ".join(re.findall(r"\w+", normalize(text)))
    match = _EATEN_ES.fullmatch(spoken) or _EATEN_EN.fullmatch(spoken)
    if not match:
        return None
    found = match.groupdict()
    code = next((c for c in _MEALS if any(found.get(f"{c}_{k}") for k in ("verb", "es", "en"))), "")
    if found.get("verb") in ("have", "had") and not code:
        # «What did I have today» también puede ser una cita.
        return None
    if found.get("day_a") and found.get("day_b"):
        return None
    return _DAYS[found.get("day_a") or found.get("day_b") or "hoy"], code


def _listed(parts: list[str], english: bool) -> str:
    vowel = re.match(r"h?i(?!e)", normalize(parts[-1]))
    joiner = " and " if english else " e " if vowel else " y "
    return ", ".join(parts[:-1]) + (joiner if len(parts) > 1 else "") + parts[-1]


def describe_meals(data: NutritionRecord, back: int, code: str, english: bool) -> str:
    """Solo lo registrado. Que falte un registro no significa que la persona no comió."""
    day = data.date - timedelta(days=back)
    when = (("today", "yesterday", "the day before yesterday") if english
            else ("hoy", "ayer", "anteayer"))[back]
    rows = {
        row.meal_code: [name.strip() for name in row.foods or [] if _NAME.fullmatch(name.strip())]
        for row in data.history
        if row.date == day and row.meal_code in _MEALS and code in ("", row.meal_code)
    }
    if not rows:
        what = _MEALS[code][int(english)] if code else ""
        if english:
            what = what or "any meals"
            return f"You haven't logged {what} for {when}. Want to tell me what you had?"
        what = f"{'la' if code in ('mer', 'cen') else 'el'} {what}" if code else "comidas"
        return f"No tienes {what} en tu registro de {when}. ¿Quieres contarme qué comiste?"
    place = {c: "for" if english else "en la" if c in ("mer", "cen") else "en el" for c in _MEALS}
    known = [
        f"{place[c]} {names[int(english)]}, {_listed(rows[c][:5], english).lower()}"
        for c, names in _MEALS.items() if rows.get(c)
    ]
    unnamed = [names[int(english)] for c, names in _MEALS.items() if c in rows and not rows[c]]
    answer = f"{when.capitalize()}, {'; '.join(known)}." if known else ""
    if unnamed:
        also = (" also" if english else " también") if known else ""
        listed = _listed(unnamed, english)
        answer += (
            f" You{also} logged {listed} {when}, without the foods." if english
            else f" {when.capitalize()}{also} registraste {listed}, "
            "sin el detalle de los alimentos."
        )
    return answer.strip()


async def eaten_reply(question: tuple[int, str], user_id: str, english: bool) -> str:
    result = await read_record("nutrition", user_id)
    if result.status in ("ok", "empty") and isinstance(result.data, NutritionRecord):
        answer = describe_meals(result.data, *question, english)
        if not classify_output(answer):
            return answer
    return (
        "I couldn't check your meals right now. You can see them in your nutrition history."
        if english
        else "Ahora no pude consultar tus comidas. Puedes verlas en el historial de alimentación."
    )


def describe_notices(data: NoticesRecord, english: bool) -> str:
    if not data.unread_count:
        return "You have no unread notifications." if english else "No tienes avisos sin leer."
    spoken = []
    for item in data.items:
        title = (item.title or "").strip()
        kind = next((k for k in _KINDS if item.type.startswith(k[0])), None)
        # El título se guarda en español. En inglés se dice de qué trata.
        if not english and _TITLE.fullmatch(title) and not classify_output(title):
            text = title.rstrip(".,;: ")
        else:
            text = kind[1 + int(english)] if kind else "a notice" if english else "un aviso"
        if text not in spoken:
            spoken.append(text)
    count = data.unread_count
    head = (
        f"You have {count} unread notification{'s' if count > 1 else ''}" if english
        else f"Tienes {count} avisos sin leer" if count > 1 else "Tienes un aviso sin leer"
    )
    if not spoken:
        return head + "."
    if count > len(data.items):
        head += ". The latest" if english else ". Los más recientes"
    return f"{head}: {'; '.join(spoken)}."


async def notices_summary(user_id: str, english: bool) -> str | None:
    """None si no se pueden consultar: entonces se abre la bandeja, como antes."""
    result = await read_record("notices", user_id)
    if result.status in ("ok", "empty") and isinstance(result.data, NoticesRecord):
        return describe_notices(result.data, english)
    return None
