"""Acciones móviles. Nunca exponer identidad de paciente o argumentos arbitrarios."""

import json
from datetime import date, datetime
from decimal import Decimal

from langchain_core.messages import ToolMessage

from app.vita.capture import PENDING_ARTIFACT
from app.vita.routing import headache_intake

_LABELS = {
    "close_day": ("Cerrar el día", "Close day"),
    "complete_exercise": ("Registrar ejercicio", "Log exercise"),
    "complete_protocol_step": ("Completar paso", "Complete step"),
    "snooze_dose": ("Posponer aviso", "Snooze reminder"),
    "record_symptom": ("Reportar síntoma", "Report symptom"),
    "record_water": ("Registrar agua", "Log water"),
    "record_measurement": ("Registrar medición", "Log measurement"),
    "record_prn_dose": ("Registrar toma a demanda", "Log as-needed intake"),
    "record_medication_dose": ("Registrar toma", "Log dose"),
    "record_meal": ("Registrar comida", "Log meal"),
    "record_checkin": ("Registrar ánimo", "Log mood"),
}
_FIELDS = {
    "close_day": (
        "localDate",
        "day",
        "adherence",
        "sleepHours",
        "energy",
        "pain",
        "completedExercise",
    ),
    "complete_exercise": ("localDate", "day", "minutes"),
    "complete_protocol_step": ("step", "localDate"),
    "snooze_dose": ("scheduledAt", "snoozeMinutes"),
    "record_symptom": ("symptom", "severity"),
    "record_water": ("amountMl",),
    "record_measurement": ("metricCode", "value", "unitCode"),
    "record_prn_dose": ("prnName", "observedAt"),
    "record_medication_dose": ("scheduledAt", "status"),
    "record_meal": ("mealCode", "calories", "proteinG", "carbsG", "fatG", "fiberG"),
    "record_checkin": ("moodScore", "localDate"),
}


def proposal_actions(messages, language):
    """Solo al serializar JSON/SSE. La credencial opaca permanece fuera del prompt."""
    actions = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name not in _FIELDS:
            continue
        artifact = message.artifact
        if not isinstance(artifact, dict) or artifact.get("kind") != PENDING_ARTIFACT:
            continue
        try:
            result = json.loads(message.content)
            (proposal,) = artifact["proposals"]
            data = result["data"]
            if (
                message.status != "success"
                or result["status"] != "proposed"
                or result["saved"] is not False
                or proposal["tool"] != message.name
                or data["tool"] != message.name
                or proposal["channel"] == "vita_whatsapp"
            ):
                continue
            program = data.get("program") or {}
            row = {
                **(data.get("closure") or {}),
                **data,
                **(data.get("protocol") or {}),
                **program,
                **(program.get("meal") or {}),
            }
            fields = {
                key: row[key]
                for key in (*_FIELDS[message.name], "observedAt")
                if isinstance(row.get(key), (str, int, float))
            }
            if message.name == "record_meal" and proposal.get("meal_items"):
                allowed = ("name", "portion", "calories", "proteinG", "carbsG", "fatG")
                fields["items"] = [
                    {key: item[key] for key in allowed if item.get(key) is not None}
                    for item in proposal["meal_items"]
                ]
            if message.name == "close_day":
                fields["symptoms"] = data["closure"]["symptoms"]
            if _FIELDS[message.name][0] not in fields:
                continue
            actions.append(
                {
                    "type": "capture_proposal",
                    "kind": message.name,
                    "proposalId": proposal["token"],
                    "expiresAt": proposal["expires_at"],
                    "requiresAdditionalConfirmation": proposal["requires_additional_confirmation"],
                    "resumen": (
                        ("Comida estimada", "Estimated meal")
                        if message.name == "record_meal" and data.get("estimated") is True
                        else _LABELS[message.name]
                    )[int(language == "en")],
                    "campos": fields,
                }
            )
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
    return actions


# Los recursos con identidad (podcast y evaluaciones) siguen requiriendo lectura v1.
VITA_DESTINATIONS = {
    "home": ("inicio", "home"),
    "wellness-plan": ("plan", "plan de bienestar", "wellness plan"),
    "protocol": ("protocolo", "programa", "protocol", "program"),
    "wellness-diet": ("nutricion", "dieta", "nutrition", "diet"),
    "wellness-exercise": ("ejercicio", "ejercicios", "exercise", "workout"),
    "wellness-vitals": ("signos vitales", "vitales", "vitals", "vital signs"),
    "wellness-checkin": ("cierre del dia", "check-in", "checkin", "daily check-in"),
    "wellness-notifications": ("notificaciones", "avisos", "notifications"),
    "wellness-goal": ("meta", "objetivo", "goal"),
    "wellness-privacy": ("privacidad", "privacy"),
    "wellness-year": ("ano", "vista anual", "year"),
    "prof": ("perfil", "profile"),
    "com": ("comunidad", "community"),
    "medications": ("medicamentos", "medicacion", "medications"),
    "wellness-supplements": ("suplementos", "supplements"),
    "wellness-supplements-new": ("nuevo suplemento", "new supplement"),
    "wellness-symptoms": ("sintomas", "symptoms"),
    "wellness-emergency": ("contacto de emergencia", "emergency contact"),
    "wellness-weight": ("peso", "peso e imc", "weight", "weight and bmi"),
    "wellness-pace": ("acelerar", "pace"),
}


def navigation_action(text):
    import re

    from app.vita.routing import normalize

    match = re.fullmatch(
        r"(?:por favor,? |please )?(?:abre(?:me)?|llevame a|ir a|open|take me to|go to) "
        r"(?:(?:mi|mis|el|la|los|las|my|the) )?([\w -]+?)(?:,? por favor| please)?[.!?]*",
        normalize(text.strip()),
    )
    if match:
        for destination, names in VITA_DESTINATIONS.items():
            if match[1] in names:
                return {"type": "navigate", "destination": destination}
    return None


_MEALS = {
    "des": ("el desayuno", "breakfast"),
    "alm": ("el almuerzo", "lunch"),
    "mer": ("la merienda", "your snack"),
    "cen": ("la cena", "dinner"),
}


def _day_confirmation(fields, language):
    symptoms = fields.get("symptoms")
    labels = {
        "mareo": "dizziness",
        "hambre": "hunger",
        "fatiga": "fatigue",
        "insomnio": "insomnia",
        "nauseas": "nausea",
    }
    if not isinstance(symptoms, list) or any(
        not isinstance(value, str) or value not in labels for value in symptoms
    ):
        return None
    if any(
        type(fields.get(k)) not in (int, float)
        for k in ("adherence", "sleepHours", "energy", "pain")
    ):
        return None
    exercise = fields.get("completedExercise")
    if type(exercise) is not bool or not 0 <= fields["adherence"] <= 1:
        return None
    percent = format((Decimal(str(fields["adherence"])) * 100).normalize(), "f")
    sleep, energy, pain = fields["sleepHours"], fields["energy"], fields["pain"]
    if language == "en":
        symptoms_text = ", ".join(labels[x] for x in symptoms) or "none"
        return (
            f"You reported {percent}% adherence, {sleep} h of sleep, energy {energy}/5 "
            f"and pain {pain}/10. You answered '{'yes' if exercise else 'no'}' for exercise. "
            f"You listed {symptoms_text} under symptoms. "
            "Can you confirm closing today with this report?"
        )
    symptoms_text = ", ".join(symptoms).replace("nauseas", "náuseas") or "ninguno"
    return (
        f"Indicaste una adherencia del {percent}%, {sleep} h de sueño, energía {energy}/5 "
        f"y dolor {pain}/10. En ejercicio indicaste «{'sí' if exercise else 'no'}». "
        f"En síntomas indicaste «{symptoms_text}». ¿Confirmas el cierre de hoy con estos datos?"
    )


def prn_conflict(message, language, report):
    if message.name not in ("record_prn_dose", "confirm_capture"):
        return None
    try:
        result = json.loads(message.content)
    except (TypeError, ValueError):
        return None
    if not isinstance(result, dict) or result.get("saved") is not False:
        return None
    if message.name == "confirm_capture":
        rows = result.get("results")
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            return None
        result = rows[0]
        if result.get("tool") != "record_prn_dose":
            return None
    if message.name == "record_prn_dose" and result.get("code") in {
        "tool_timeout",
        "vita_capture_unavailable",
        "vita_capture_forbidden",
    }:
        return (
            "I couldn't check your plan. Nothing was logged. Please try again."
            if language == "en"
            else "No pude consultar tu pauta. No registré nada. ¿Lo intentamos de nuevo?"
        )
    if result.get("code") == "vita_capture_prn_unavailable":
        if headache_intake(report):
            return (
                "I'm sorry your head hurt. I couldn't find this medication in your "
                "as-needed plan, so I didn't log it. "
                "Would you like to log the headache as mild, moderate or severe?"
                if language == "en"
                else "Siento que te haya dolido la cabeza. No encontré una pauta a demanda "
                "para ese medicamento y no lo registré. "
                "¿Quieres que anote el dolor de cabeza como leve, moderado o intenso?"
            )
        return (
            "I couldn't find this medication in your as-needed plan. "
            "Your doctor can add it if appropriate."
            if language == "en"
            else "No encontré una pauta a demanda vigente para ese medicamento. "
            "Tu médico puede añadirla si corresponde."
        )
    if result.get("code") not in (
        "vita_capture_prn_interval",
        "vita_capture_prn_limit",
    ):
        return None
    return (
        "I couldn't record this intake against your current prescription. Please ask your doctor."
        if language == "en"
        else "No pude registrar la toma con tu pauta actual. Consulta con tu médico."
    )


def reminder_reply(message, language):
    """Only describe a schedule supplied by BACK. A proposal is not a saved reminder."""
    en = language == "en"
    unavailable = (
        "I couldn't check the reminder. Please review your alerts in Medications."
        if en
        else "No pude comprobar el aviso. Puedes revisar tus alertas en Medicamentos."
    )
    try:
        result = json.loads(message.content)
        status = result["status"]
        local = datetime.fromisoformat(result["local"]) if result.get("local") else None
        clock = local.strftime("%H:%M") if local else ""
        if status == "proposed":
            minutes = result["data"]["snoozeMinutes"]
            duration = {
                15: ("un cuarto de hora", "a quarter of an hour"),
                30: ("media hora", "half an hour"),
                60: ("una hora", "one hour"),
            }[minutes][int(en)]
            if en:
                which = f" for the {clock} dose" if clock else ""
                return f"Should I snooze the reminder{which} for {duration}?"
            which = f" de la toma de las {clock}" if clock else ""
            return f"¿Confirmas que posponga {duration} el aviso{which}?"
        if status == "ambiguous":
            return (
                "Several doses are due at the same time. Which reminder do you mean?"
                if en
                else "Hay varias tomas pendientes a la misma hora. ¿Cuál quieres posponer?"
            )
        if status == "snoozed" and clock:
            return (
                f"That reminder is already set for {clock}."
                if en
                else f"Ya tienes ese aviso programado para las {clock}."
            )
        if status == "none":
            lead = (
                "There's no pending reminder to snooze."
                if en
                else "No hay avisos pendientes que pueda posponer."
            )
            if not local:
                return lead + (
                    " I couldn't find another scheduled dose."
                    if en
                    else " No veo otra toma programada en los próximos días."
                )
            days = (local.date() - date.fromisoformat(result["today"])).days
            when = {0: ("hoy", "today"), 1: ("mañana", "tomorrow")}.get(
                days, (local.strftime("el %d/%m"), local.strftime("on %m/%d"))
            )[int(en)]
            return lead + (
                f" Your next dose is scheduled for {when} at {clock}."
                if en
                else f" La próxima toma está programada para {when} a las {clock}."
            )
    except (KeyError, ValueError, TypeError, AttributeError):
        pass
    return unavailable


_METRICS = {
    "weight": ("tu peso", "your weight", "kg"),
    "heart_rate": ("tu pulso", "your heart rate", "bpm"),
    "systolic_bp": ("tu presión sistólica", "your systolic pressure", "mmHg"),
    "diastolic_bp": ("tu presión diastólica", "your diastolic pressure", "mmHg"),
    "o2_saturation": ("tu saturación", "your oxygen saturation", "%"),
    "temperature_c": ("tu temperatura", "your temperature", "°C"),
}
_SEVERITY = {"mild": ("leve", "mild"), "moderate": ("moderada", "moderate"),
             "severe": ("intensa", "severe")}


def _spoken_confirmation(kind, fields, language):
    """Pregunta de voz con los valores de la propuesta firmada, no con los del modelo."""
    en = language == "en"
    if kind == "record_water":
        what = (f"{fields['amountMl']} ml of water" if en else f"{fields['amountMl']} ml de agua")
    elif kind == "record_measurement":
        metric = _METRICS.get(fields["metricCode"])
        if not metric or type(fields.get("value")) not in (int, float):
            return None
        amount = f"{fields['value']:g}"
        amount = amount if en else amount.replace(".", ",")
        unit = metric[2] if metric[2] == "%" else f" {metric[2]}"
        what = f"{metric[int(en)]}: {amount}{unit}"
    elif kind == "record_checkin":
        score = fields["moodScore"]
        what = f"your mood as {score} out of 5" if en else f"tu ánimo en {score} de 5"
    elif kind == "record_symptom" and fields.get("severity") in _SEVERITY:
        level = _SEVERITY[fields["severity"]][int(en)]
        what = (
            f"the symptom you described as {level}"
            if en
            else f"el síntoma que indicaste con intensidad {level}"
        )
    else:
        return None
    return f"Can you confirm logging {what}?" if en else f"¿Confirmas que registre {what}?"


def _spoken_portions(message, language):
    """Distingue lo dicho de lo estimado. Sin estimaciones basta el resumen habitual."""
    import re

    (proposal,) = message.artifact["proposals"]
    foods = proposal.get("foods") or []
    if not any(food["estimated"] for food in foods):
        return None
    en = language == "en"
    unit = "grams of" if en else "gramos de"

    def listed(parts):
        joiner = " and " if en else " e " if re.match(r"h?i", parts[-1]) else " y "
        return ", ".join(parts[:-1]) + (joiner if len(parts) > 1 else "") + parts[-1]

    # Los gramos estimados se ven en la tarjeta. En voz, una lista de cifras no se sigue.
    said = listed([
        food["name"] if food["estimated"] else f"{food['grams']} {unit} {food['name']}"
        for food in foods
    ])
    guessed = [food["name"] for food in foods if food["estimated"]]
    if len(foods) == 1:
        return f"{said}" + (". I estimated the portion" if en else ", con una porción estimada")
    if len(guessed) == len(foods):
        return f"{said}" + (". I estimated the portions" if en else ", con porciones estimadas")
    names = listed(guessed)
    if en:
        return f"{said}. I estimated the {names}"
    return f"{said}. La porción de {names} es estimada"


def unknown_food(turn) -> bool:
    """La última herramienta no reconoció un alimento de la comida."""
    if not turn or getattr(turn[-1], "name", None) != "record_meal":
        return False
    return "vita_capture_unknown_food" in str(turn[-1].content)


def _rejected_proposal(message, language):
    """Sin propuesta no hay nada que confirmar: el modelo no decide esta respuesta."""
    if message.name not in _FIELDS or not isinstance(message.content, str):
        return None
    try:
        result = json.loads(message.content)
    except ValueError:
        return None
    if not isinstance(result, dict) or result.get("status") != "unavailable":
        return None
    if result.get("code") == "vita_capture_enrollment_unavailable":
        return (
            "I couldn't log it. Your account doesn't have an active plan for this record yet. "
            "Nothing was saved."
            if language == "en"
            else "No pude registrarlo. Tu cuenta aún no tiene un plan activo para ese dato. "
            "No guardé nada."
        )
    if result.get("code") == "vita_capture_unknown_food":
        food = result.get("food")
        if language == "en":
            what = f"I don't have {food} in my food list." if food else "I don't know that food."
            return f"{what} What was in it?"
        what = f"No tengo {food} en mi lista de alimentos." if food else "No conozco ese alimento."
        return f"{what} ¿Qué llevaba?"
    if result.get("code") in {"vita_capture_unavailable", "tool_timeout"}:
        return (
            "I couldn't prepare that record. Nothing was saved. Please tell me again."
            if language == "en"
            else "No pude preparar ese registro. No guardé nada. Dímelo otra vez, por favor."
        )
    return None


def _confirmed_capture(message, language):
    """Tras el sí, lo que dice Vita sale del recibo. El modelo llegó a negar un dato guardado."""
    if message.name != "confirm_capture" or not isinstance(message.content, str):
        return None
    try:
        result = json.loads(message.content)
    except ValueError:
        return None
    if not isinstance(result, dict):
        return None
    en = language == "en"
    if result.get("status") == "unavailable":
        if result.get("code") in {"tool_timeout", "tool_unavailable"}:
            rows = [{"status": "failed", "code": "tool_timeout"}]
        elif result.get("code") == "vita_capture_summary_not_delivered":
            return (
                "The card is no longer open, so I didn't save it. Tell me again what to log."
                if en
                else "La tarjeta ya no está abierta y no lo guardé. Dime otra vez qué registro."
            )
        else:
            return "I couldn't save it." if en else "No pude guardarlo."
    else:
        rows = result.get("results")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        return None
    if rows[0].get("status") == "recorded" and rows[0].get("receipt_id"):
        return "Done, it's saved." if en else "Listo, ya quedó guardado."
    if rows[0].get("code") in {"tool_timeout", "vita_capture_unavailable"}:
        # Puede haberse guardado: ni se afirma ni se niega, y no se pide repetir la orden.
        return (
            "I can't tell yet if it was saved. Check your log before entering it again."
            if en
            else "Aún no sé si quedó guardado. Mira tu registro antes de anotarlo otra vez."
        )
    return "I couldn't save it." if en else "No pude guardarlo."


def capture_confirmation(turn, language, report="", *, voice=False):
    """Summarize one pending proposal, never a saved record or a plan target."""
    if not turn:
        return None
    if voice and (rejected := _rejected_proposal(turn[-1], language)):
        return rejected
    if turn[-1].name == "snooze_dose":
        return reminder_reply(turn[-1], language)
    if conflict := prn_conflict(turn[-1], language, report):
        return conflict
    if voice and (outcome := _confirmed_capture(turn[-1], language)):
        return outcome
    actions = proposal_actions(turn, language)
    if len(actions) != 1 or actions[0]["requiresAdditionalConfirmation"]:
        return None
    action = actions[0]
    if action["kind"] != turn[-1].name:
        return None
    fields = action["campos"]
    if action["kind"] == "record_symptom" and fields.get("symptom") in {
        "dolor de cabeza",
        "headache",
    }:
        return (
            "Can I log the headache with the severity you reported?"
            if language == "en"
            else "¿Confirmas que anote el dolor de cabeza con la intensidad que indicaste?"
        )
    if voice and (spoken := _spoken_confirmation(action["kind"], fields, language)):
        return spoken
    if action["kind"] == "record_prn_dose":
        return (
            "Can you confirm logging the as-needed medication you just took?"
            if language == "en"
            else "¿Confirmas que registre la toma a demanda que acabas de indicar?"
        )
    if action["kind"] == "close_day":
        return _day_confirmation(fields, language)
    if action["kind"] == "record_meal":
        meal = _MEALS.get(fields.get("mealCode"))
        kcal = fields.get("calories")
        if not meal or type(kcal) not in (int, float) or not 0 < kcal < float("inf"):
            return None
        if json.loads(turn[-1].content)["data"].get("estimated") is not True:
            return None
        if spoken := _spoken_portions(turn[-1], language):
            return (
                f"For {meal[1]}: {spoken}. In total, {kcal} kcal. Can you confirm?"
                if language == "en"
                else f"Para {meal[0]}: {spoken}. En total, {kcal} kcal. ¿Confirmas?"
            )
        if language == "en":
            return f"I estimate {kcal} kcal for {meal[1]}. Can you confirm?"
        return f"Estimo {kcal} kcal para {meal[0]}. ¿Confirmas?"
    if action["kind"] != "complete_exercise":
        return None
    date = fields.get("localDate")
    minutes = action["campos"].get("minutes")
    if type(minutes) is not int or minutes <= 0:
        return None
    from datetime import date as calendar_date

    try:
        day = calendar_date.fromisoformat(date).isoformat()
    except (ValueError, TypeError):
        return None
    if language == "en":
        return f"Can you confirm the record of your session on {day} ({minutes} minutes)?"
    return f"¿Confirmas que registre tu sesión del {day} ({minutes} minutos)?"
