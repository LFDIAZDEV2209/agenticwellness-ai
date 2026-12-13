"""Respuestas de voz para preguntas concretas con evidencia del turno."""

import re

from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from app.vita.contracts import ContextEnvelope, NextStepData
from app.vita.routing import capability_scope, normalize

_STEPS = {
    "log_medication": (
        "¿Ya tomaste tu medicamento o lo omitiste?",
        "Did you take or skip your medication?",
    ),
    "log_supplement": (
        "¿Ya tomaste tu suplemento o lo omitiste?",
        "Did you take or skip your supplement?",
    ),
    "complete_assessment": (
        "¿Quieres empezar la evaluación pendiente?",
        "Want to start your pending assessment?",
    ),
    "log_weight": ("¿Quieres registrar tu peso?", "Want to log your weight?"),
    "complete_checkin": (
        "¿Quieres cerrar el día y anotar si tuviste síntomas?",
        "Want to check in and note any symptoms today?",
    ),
    "log_meal": ("¿Quieres registrar tu comida?", "Want to log your meal?"),
    "open_podcast": ("¿Quieres escuchar el pódcast de hoy?", "Want to listen to today's podcast?"),
    "open_exercise": ("¿Quieres revisar la rutina de hoy?", "Want to review today's routine?"),
    "review_vitals_task": (
        "¿Quieres revisar tus mediciones pendientes?",
        "Want to review your pending measurements?",
    ),
}


def next_step_reply(utterance, turn, language):
    if not turn or not isinstance(turn[-1], ToolMessage):
        return None
    scope = capability_scope(utterance, unambiguous=True)
    if scope != "next_step" or turn[-1].name != "get_my_next_step":
        return None
    message = turn[-1]
    en = language == "en"
    if message.status == "success" and isinstance(message.content, str):
        try:
            result = ContextEnvelope.model_validate_json(message.content)
            if result.status == "ok":
                kind = NextStepData.model_validate(result.data).next_step.kind
                return _STEPS[kind][int(en)]
            if result.status == "empty":
                return (
                    "I found no specific next step."
                    if en
                    else "No encontré un paso concreto pendiente."
                )
        except ValidationError:
            pass
    return "I couldn't verify your next step." if en else "No pude verificar tu siguiente paso."


# El proveedor ya saludó. Eliminar solo el preámbulo, antes del límite de frases.
_OPENING = re.compile(
    r"^(?:(?:¡?hola|hi|hey|hello)\b(?:[, !.]+(?:soy|i['\u2019]m|i am) vita\b)?|"
    r"ya verifico|d[eé]jame revisar|"
    r"estoy aqu[ií] (?:si necesitas ayuda|cuando quieras escribir tu pregunta))"
    r"(?:[!.,…\s]+|$)",
    re.I,
)


def direct_answer(
    text: str, language: str | None, *, utterance: str = "", greeted: bool = False
) -> str:
    answer = text.strip()
    for _ in range(2):
        answer = _OPENING.sub("", answer)
    if answer == text.strip():
        return text
    if answer and not re.fullmatch(
        r"(?:¿?en qu[eé] (?:te )?(?:puedo ayudar|ayudo)|what can i help you with|"
        r"¿?hay algo espec[ií]fico en lo que pueda apoyarte|"
        r"how can i help(?: you)?)(?: today| hoy)?[?.!]*",
        answer,
        re.I,
    ):
        return answer
    # Only a standalone greeting has no unanswered question. Never discard a
    # substantive answer or replay the provider's welcome in a live session.
    if re.fullmatch(
        r"(?:hola|buenos dias|buenas tardes|buenas noches|hello|hi|hey|good morning|good evening)"
        r"(?:[,! ]+vita)?",
        normalize(utterance).strip(" ¡!¿?.,"),
    ):
        if greeted:
            return (
                "What would you like to do today?"
                if language == "en"
                else "¿Qué te gustaría hacer hoy?"
            )
        return "Hello." if language == "en" else "Hola."
    return "Could you repeat the question?" if language == "en" else "¿Puedes repetir la pregunta?"
