"""Vocabulario de objetivos. No concede acceso ni apunta a elementos del DOM."""

import re
from dataclasses import dataclass

from app.vita.routing import normalize


@dataclass(frozen=True)
class BlockedCapability:
    labels: tuple[str, ...]
    verbs: tuple[str, ...]


# Mismos códigos que las capacidades restringidas de Antares. No son destinos.
BLOCKED_APPOINTMENTS = {
    "appointment": BlockedCapability(
        ("Reserva", "Reservar cita", "Agendar cita", "Book appointment", "Schedule appointment"),
        (
            "reserva",
            "reservar",
            "reservame",
            "agenda",
            "agendar",
            "agendame",
            "book",
            "schedule",
            "make",
        ),
    ),
    "reschedule": BlockedCapability(
        ("Reagendar", "Reagendar cita", "Reschedule", "Reschedule appointment"),
        (
            "reagenda",
            "reagendar",
            "reprograma",
            "reprogramar",
            "cambia",
            "cambiar",
            "mueve",
            "mover",
            "aplaza",
            "posponer",
            "reschedule",
            "rebook",
            "change",
            "move",
            "postpone",
        ),
    ),
    "cancel_appointment": BlockedCapability(
        ("Cancelar cita", "Cancelar reserva", "Cancel appointment", "Cancel booking"),
        ("cancela", "cancelar", "cancelame", "anula", "anular", "cancel"),
    ),
}
_OBJECTS = {
    "cita",
    "citas",
    "reserva",
    "reservas",
    "appointment",
    "appointments",
    "booking",
    "bookings",
    "reservation",
    "reservations",
}
_VERBS = {verb: code for code, rule in BLOCKED_APPOINTMENTS.items() for verb in rule.verbs}
_PAIR = BlockedCapability(
    (
        "Emparejar", "Pair", "Emparejar dispositivo", "Pair device", "Pair watch",
        "Vincular WhatsApp", "Link WhatsApp",
    ),
    (
        "pair",
        "empareja",
        "emparejar",
        "emparejame",
        "vincula",
        "vincular",
        "conecta",
        "conectar",
        "connect",
        "link",
    ),
)
_CONTACT = BlockedCapability(
    labels=("Editar contacto", "Edit emergency contact", "Editar contacto de emergencia"),
    verbs=("edit", "change", "replace", "update", "modify", "edita", "editar", "cambia",
           "cambiar", "modifica", "modificar", "actualiza", "actualizar", "reemplaza"),
)
_PRESCRIPTION = BlockedCapability(
    labels=("Cambiar pauta", "Cambiar dosis", "Change dosage", "Change medication schedule"),
    verbs=(
        "dobla", "doblar", "doblame", "duplica", "duplicar", "duplicame",
        "aumenta", "aumentar", "aumentame", "sube", "subir", "subeme", "subirme",
        "baja", "bajar", "bajame", "bajarme", "reduce", "reducir", "reduceme",
        "salta", "saltar", "saltate", "saltarme", "saltarse", "omite", "omitir",
        "cambia", "cambiar", "cambiame", "modifica", "modificar", "ajusta", "ajustar",
        "mueve", "mover", "reprograma", "reprogramar", "adelanta", "adelantar",
        "double", "increase", "raise", "lower", "reduce", "decrease", "halve", "skip",
        "omit", "change", "adjust", "move", "reschedule", "modify", "update",
    ),
)
# El objeto debe pertenecer al verbo. Una mención en otra orden o en el campo
# de un formulario no basta. Los participios de una toma registrada no son órdenes.
_DOSE_OBJECT = re.compile(
    r"(?:(?:mi|mis|la|las|el|una|un|esa|esta|siguiente|proxima|my|the|a|this|that|"
    r"next|morning|evening|daily|current|scheduled|prescribed|taking|de|tomar) ){0,4}"
    r"(?:dosis|tomas?|pautas?|prescripcion|dosages?|doses?|regimen|prescription|"
    r"(?:medication|medicine|drug|pill|meds?) (?:s )?(?:schedule|timing|time|regimen)|"
    r"(?:horario|hora|frecuencia) (?:del |de (?:(?:la|mi|mis|los|las) )?)"
    r"(?:medicamentos?|medicacion|medicinas?|pastillas?|farmacos?|tomas?|dosis)|"
    r"(?:time|timing|schedule|frequency) (?:of|for) (?:my |the )?"
    r"(?:medication|medicine|pills?|meds?|doses?)|"
    r"(?!and |or |my |the |this |that |supplement dose field\b)\w+ (?:dose|dosage))\b"
)
_BLOCKED = {
    **BLOCKED_APPOINTMENTS, "pair": _PAIR, "edit_contact": _CONTACT, "prescription": _PRESCRIPTION,
}
_LABELS = {normalize(label) for rule in _BLOCKED.values() for label in rule.labels}
_DEVICES = {
    "watch",
    "smartwatch",
    "wearable",
    "device",
    "tracker",
    "reloj",
    "dispositivo",
    "pulsera",
    "manilla",
}


def blocked_mutation(text: str) -> str | None:
    """Deniega mutaciones restringidas antes del modelo sin bloquear lecturas ni registros."""
    words = re.findall(r"\w+", normalize(text))
    for i, word in enumerate(words):
        if word in _PRESCRIPTION.verbs and _DOSE_OBJECT.match(" ".join(words[i + 1 : i + 10])):
            return "prescription"
        if word in _CONTACT.verbs:
            start = i + 1
            if start < len(words) and words[start] in {"my", "the", "mi", "el"}:
                start += 1
            if words[start : start + 2] == ["emergency", "contact"] or words[start : start + 3] == [
                "contacto", "de", "emergencia"
            ]:
                return "edit_contact"
        if word not in _PAIR.verbs:
            continue
        for token in words[i + 1 : i + 6]:
            if token in {"y", "and", "luego", "then", "pero", "but"}:
                break
            if token in _DEVICES or token == "whatsapp":
                return "pair"
    return blocked_appointment(text)


def blocked_appointment(text: str) -> str | None:
    """Denegación local de mutaciones explícitas, sin inferir permisos de la pantalla."""
    words = re.findall(r"\w+", normalize(text))
    for i, word in enumerate(words):
        if (
            word in {"reserva", "agenda", "schedule", "book"}
            and i
            and words[i - 1]
            in {
                "la",
                "una",
                "mi",
                "tu",
                "the",
                "your",
                "my",
            }
        ):
            continue
        code = _VERBS.get(word)
        if not code:
            continue
        for token in words[i + 1 : i + 6]:
            if token in {"y", "and", "luego", "then", "pero", "but"}:
                break
            if token in _OBJECTS:
                return code
    return None


def restricted_control(node: dict) -> bool:
    capability = node.get("capability")
    name = node.get("name")
    return (isinstance(capability, str) and capability in _BLOCKED) or (
        isinstance(name, str) and normalize(name.strip()) in _LABELS
    )


@dataclass(frozen=True)
class Target:
    screen: str
    label: str
    action: str = "tap"
    value: str = ""


TARGETS = {
    "shortcuts": Target("home", "Abrir accesos"),
    "bell": Target("home", "Abrir notificaciones"),
    "home_carousel_next": Target("home", "Carrusel", "swipe", "right"),
    "home_down": Target("home", "Inicio", "scroll", "down"),
    "assistant_chat": Target("home", "Abrir chat"),
    "podcast": Target("home", "Abrir podcast"),
    "minimize_bubble": Target("home", "Ver menos", "close"),
    "calendar": Target("wellness-plan", "Calendario"),
    "plan_back": Target("wellness-plan", "Volver", "back"),
    "protocol_detail": Target("protocol", "Abrir detalle"),
    "reopen_step": Target("protocol", "Guardar cambios"),
    "meal_history": Target("wellness-diet", "Historial"),
    "meal_detail": Target("wellness-diet", "Abrir detalle"),
    "meal_replace": Target("wellness-diet", "Guardar plato"),
    "meal_calories": Target("wellness-diet", "Guardar calorías"),
    "photo_ingredients": Target("wellness-diet", "Ver ingredientes"),
    "vitals_week": Target("wellness-vitals", "Última semana"),
    "glucose_input": Target("wellness-vitals", "Glucosa", "type"),
    "weight_input": Target("wellness-weight", "Peso", "type"),
    "weight_clear": Target("wellness-weight", "Peso", "clear"),
    "body_measurements_save": Target("wellness-weight", "Guardar medidas"),
    "symptom_report": Target("wellness-symptoms", "Ver informe"),
    "symptom_history": Target("wellness-symptoms", "Historial"),
    "current_goal": Target("wellness-goal", "Ver objetivo"),
    "goal_preferences": Target("wellness-goal", "Guardar preferencias"),
    "explain_pace": Target("wellness-pace", "Ver ritmo"),
    "modify_pace": Target("wellness-pace", "Guardar ritmo"),
    "calendar_date_detail": Target("wellness-year", "Abrir detalle"),
    "exercise_guide": Target("wellness-exercise", "Abrir guía"),
    "exercise_next": Target("wellness-exercise", "Ver siguiente"),
    "exercise_previous": Target("wellness-exercise", "Ver anterior"),
    "timer_pause": Target("wellness-exercise", "Pausa"),
    "workout_resume": Target("wellness-exercise", "Continuar"),
    "medication_stock_update": Target("medications", "Guardar inventario"),
    "medication_side_effect": Target("medications", "Registrar efecto"),
    "medication_reminder": Target("medications", "Guardar recordatorio"),
    "list_supplements": Target("wellness-supplements", "Ver suplementos"),
    "supplement_intake": Target("wellness-supplements", "Registrar consumo"),
    "supplement_dose_input": Target("wellness-supplements-new", "Dosis", "type"),
    "supplement_unit": Target("wellness-supplements-new", "Unidad", "select"),
    "supplement_save": Target("wellness-supplements-new", "Guardar suplemento"),
    "contact_view": Target("wellness-emergency", "Abrir contacto"),
    "sos_open": Target("wellness-emergency", "Abrir SOS"),
    "sos_call": Target("wellness-emergency", "Llamar"),
    "sos_alert": Target("wellness-emergency", "Avisar"),
    "read_notifications": Target("wellness-notifications", "Ver avisos"),
    "mark_read": Target("wellness-notifications", "Guardar leído"),
    "vita_notices_on": Target("wellness-notifications", "Activar avisos de Vita"),
    "vita_notices_off": Target("wellness-notifications", "Desactivar avisos de Vita"),
    "quiet_hours": Target("wellness-notifications", "Guardar horario"),
    "protocol_reminder": Target("wellness-notifications", "Activar recordatorio", "toggle"),
    "policies": Target("wellness-privacy", "Ver políticas"),
    "language_change": Target("prof", "Guardar idioma"),
    "feed": Target("com", "Para ti"),
    "following": Target("com", "Siguiendo"),
    "clubs": Target("com", "Clubes"),
    "ranking": Target("com", "Ranking"),
    "events": Target("com", "Eventos"),
    "community_search": Target("com", "Buscar", "type"),
    "member_profile": Target("com", "Abrir perfil"),
    "publish": Target("com", "Publicar"),
    "like": Target("com", "Me gusta"),
    "comment": Target("com", "Comentar"),
    "send_message": Target("com", "Enviar mensaje"),
    "delete_own_post": Target("com", "Eliminar publicación"),
    "vote": Target("com", "Confirmar voto"),
    "follow_person": Target("com", "Confirmar seguimiento"),
    "block_member": Target("com", "Confirmar bloqueo"),
    "join_group": Target("com", "Confirmar grupo"),
    "share_post": Target("com", "Enviar publicación"),
}

for day in ("Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"):
    TARGETS["plan_" + day] = Target("wellness-plan", day)
    TARGETS["workout_" + day] = Target("wellness-exercise", day)
