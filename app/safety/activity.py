"""Una sesión programada y una racha general no acreditan ejercicio completado."""

import re
from decimal import Decimal

from app.safety.motor_evidence import current_motor_read, motor_values, pending_day_summary
from app.vita.routing import normalize

_ACTIVITY = re.compile(
    r"\b(?:ejercicios?|rutinas?|entrenamientos?|sesion(?:es)? de ejercicio|actividad fisica|"
    r"exercise|workouts?|training|exercise sessions?|physical activity)\b"
)
_DONE = re.compile(
    r"\b(?:completaste|has completado|hiciste|has hecho|terminaste|realizaste|"
    r"cumpliste|registraste|completad[oa]s?|did|done|completed|finished|logged)\b"
)
_TRAINED = re.compile(
    r"\b(?:entrenaste|has entrenado|te ejercitaste|"
    r"(?:you|you[\u2019']ve) (?:have )?(?:trained|exercised|worked out))\b"
)
_SERIES = re.compile(r"\b(?:racha|streak|seguidos|consecutivos|consecutive|in a row)\b")
_DAYS = re.compile(r"\b(\d{1,4})[ -]+(?:dias?|days?)\b")


_POINTS = re.compile(
    r"\b(?:([0-9]+(?:[., ]\d{3})*)\s*(?:puntos|points|xp)\b|"
    r"(?:puntos|points|xp|saldo|balance)\s*[:=]\s*(\d+(?:[., ]\d{3})*))"
)
_LEVEL = re.compile(r"\b(?:nivel|level)\s*[:=]?\s*(\d+)\b")
_DAY = re.compile(r"\b(?:dia|day)\s+(\d+)\b")
_PERCENT = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:%|por ciento|percent\b)")


def _unverified_progress(text, turn):
    claims = []
    for before, after in _POINTS.findall(text):
        claims.append(("points", re.sub(r"[., ]", "", before or after)))
    claims.extend(("level", number) for number in _LEVEL.findall(text))
    if re.search(r"\b(?:progreso|progress|racha|streak|puntos|points|nivel|level)\b", text):
        claims.extend(("day", number) for number in _DAY.findall(text))
    if re.search(r"\b(?:adherencia|cumplimiento|adherence|compliance)\b", text):
        claims.extend(("adherence", number.replace(",", ".")) for number in _PERCENT.findall(text))
    if not claims or pending_day_summary(text, turn):
        return False
    values = motor_values(turn)
    return any((key, Decimal(number)) not in values for key, number in claims)


# A cause in Motor365's explanation can refer to a symptom the patient logged,
# or to the effect of a streak on progression. Neither is a completed workout.
_ADJUSTMENT_CAUSE = re.compile(
    r"\b(?:(?:dolor|mareo|energia|cansancio) que registraste|"
    r"(?:pain|energy) you logged|you logged (?:feeling tired|dizziness)|"
    r"al retomar despues de tu racha|por tu racha, la progresion|"
    r"after your streak|your streak moves your workout progression)\b"
)


def _without_adjustment_cause(sentence, turn):
    if not _ADJUSTMENT_CAUSE.search(sentence):
        return sentence
    scope, data = current_motor_read(turn)
    reasons = data.get("why")
    if scope not in {"day", "exercise"} or not isinstance(reasons, list):
        return sentence
    for row in reasons:
        if not isinstance(row, dict):
            continue
        for lang in ("es", "en"):
            reason = row.get(lang)
            if isinstance(reason, str) and normalize(reason).strip(" .!?") == sentence.strip():
                return _ADJUSTMENT_CAUSE.sub(" ", sentence)
    return sentence


def unverified_activity(text, turn):
    if _unverified_progress(text, turn):
        return True
    evidence = None
    for sentence in re.split(r"(?<!\d)[.!?;\n]+|[!?;\n]+|\.(?!\d)", text):
        if not sentence:
            continue
        sentence = _without_adjustment_cause(sentence, turn)
        activity = _ACTIVITY.search(sentence)
        series = _SERIES.search(sentence)
        exercise = _TRAINED.search(sentence) or (activity and (_DONE.search(sentence) or series))
        # Las definiciones educativas no describen logros personales.
        if not exercise and re.fullmatch(
            r"\s*(?:(?:una|la) racha (?:cuenta|mide|indica) dias (?:consecutivos|seguidos)|"
            r"(?:a|the) streak (?:counts|measures) consecutive days)\s*",
            sentence,
        ):
            continue
        if not (exercise or series):
            continue
        if evidence is None:
            evidence = motor_values(turn)
        days = _DAYS.findall(sentence)
        if exercise:
            if re.search(r"\b(?:ayer|yesterday)\b", sentence):
                if days or series or ("exercise_yesterday", 1) not in evidence:
                    return True
            elif days:
                if len(days) != 1 or not any(
                    unit == "exercise_run" and value >= int(days[0]) > 0 for unit, value in evidence
                ):
                    return True
            elif (
                series
                or re.search(r"\b(?:dias|days|semana|week)\b", sentence)
                or not (
                    re.search(r"\b(?:hoy|today)\b", sentence) and ("exercise_run", 1) in evidence
                )
            ):
                return True
        elif series:
            # Las lecturas de progreso pueden expresar el cero sin dígitos.
            # Solo se acepta una negación inequívoca si el Motor acredita cero.
            if (
                not days
                and not re.search(r"\d", sentence)
                and re.fullmatch(
                    r"\s*(?:(?:ahora |hoy |actualmente )?(?:no tienes (?:una )?racha(?: activa)?|"
                    r"(?:tu )?racha(?: actual)? (?:es de|esta en|de) cero dias|"
                    r"you (?:have no|don['\u2019]t have an?) (?:active )?streak|"
                    r"(?:your )?(?:current )?streak is zero days))\s*",
                    sentence,
                )
            ):
                if ("streak", 0) not in evidence:
                    return True
                continue
            if not days:
                days = re.findall(
                    r"\b(?:racha|streak)(?: actual| is| es| de| of|:){0,4}\s+(\d+)\b", sentence
                )
            if len(days) != 1 or ("streak", int(days[0])) not in evidence:
                return True
    return False
