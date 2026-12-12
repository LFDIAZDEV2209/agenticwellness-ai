"""Una sesión programada y una racha general no acreditan ejercicio completado."""

import re

from app.safety.motor_evidence import motor_values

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


def unverified_activity(text, turn):
    evidence = None
    for sentence in re.split(r"[.!?;\n]+", text):
        if not sentence:
            continue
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
            if not days:
                days = re.findall(
                    r"\b(?:racha|streak)(?: actual| is| es| de| of|:){0,4}\s+(\d+)\b", sentence
                )
            if len(days) != 1 or ("streak", int(days[0])) not in evidence:
                return True
    return False
