"""Guía del entrenamiento vigente. En el hilo solo se conserva el cursor y la referencia."""

import hashlib
import json
import re

from app.vita.routing import normalize

_COMMANDS = {
    "start": (
        r"guiame (?:en|con|paso a paso en) (?:mi |el |la )?"
        r"(?:ejercicio|rutina|entrenamiento)(?: de hoy)?|guide me through (?:my |the )?workout"
    ),
    "next": r"siguiente(?: paso)?|next(?: step)?",
    "pause": r"pausa(?:r)?|pause",
    "resume": r"continuar?|reanudar?|resume|continue",
    "time": r"tiempo|cuanto dura|time|how long",
    "technique": r"tecnica|como se hace|technique|how do i do it",
    "stop": r"cancelar?|salir|cancel|stop",
}


def command(text, previous):
    text = normalize(text.strip(" ¿?¡!.,"))
    for name, pattern in _COMMANDS.items():
        if (name == "start" or previous) and re.fullmatch(pattern, text):
            return name
    return None


def guide(action, previous, data, language, owner):
    en = language == "en"
    if action == "stop":
        return ("Guide stopped." if en else "Guía cancelada."), None
    session = data.get("exercise") or {}
    items = session.get("items") if isinstance(session, dict) else None
    if not owner or not isinstance(items, list) or not items or data.get("state") == "paused":
        return ("No session available." if en else "No hay una sesión disponible."), None
    key = json.dumps(
        [owner, data.get("todayLocalDate"), data.get("day"), session], sort_keys=True, default=str
    )
    ref = hashlib.sha256(key.encode()).hexdigest()
    if action != "start" and previous["ref"] != ref:
        return (
            "Session changed. Restart the guide." if en else "La sesión cambió. Reinicia la guía."
        ), None
    cursor = {"ref": ref, "index": 0, "paused": False} if action == "start" else dict(previous)
    if action == "pause" or (cursor["paused"] and action != "resume"):
        cursor["paused"] = True
        return ("Paused. Say resume." if en else "En pausa. Di «continuar»."), cursor
    cursor["paused"] = False
    if action == "next":
        cursor["index"] += 1
    index = cursor["index"]
    if index >= len(items):
        return (
            "End of guide. Say 'log my workout' to save the session."
            if en
            else "Fin de la guía. Para guardar la sesión, di «registra mi ejercicio»."
        ), None
    try:
        item = items[index]
        instructions = item["guide"]["en" if en else "es"]
        name = instructions["n"]
        steps = instructions["s"]
        minutes = item["minutes"]
        if (
            not name
            or not isinstance(steps, list)
            or not steps
            or not isinstance(minutes, int)
            or minutes <= 0
        ):
            raise ValueError
        if action == "technique":
            return " ".join(steps), cursor
        duration = f"{minutes} " + (
            ("minute" if en else "minuto") if minutes == 1 else ("minutes" if en else "minutos")
        )
        if action == "time":
            return f"{name}, {duration}.", cursor
        label = f"Step {index + 1} of {len(items)}" if en else f"Paso {index + 1} de {len(items)}"
        return f"{label}. {name}, {duration}. {steps[0]}", cursor
    except (ValueError, TypeError, KeyError):
        return (
            "Instructions unavailable." if en else "No tengo las instrucciones de este paso."
        ), None
