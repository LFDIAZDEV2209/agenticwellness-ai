"""Catálogo versionado de mensajes proactivos de Vita (corte 1, sin LLM).

Cada disparador (T1-T5) tiene 2-3 variantes por idioma. La variante se elige de
forma determinista a partir del `event_id` (mismo evento → mismo texto en cualquier
instancia), y todo render pasa `classify_output` antes de entregarse: cualquier
valor distinto de `None` bloquea el envío.

Las variables se limitan a datos no clínicos: nombre de pila, días de racha, días
desde el último registro y el tipo del siguiente paso autorizado (AWA-222).
"""

from __future__ import annotations

from dataclasses import dataclass
from string import Formatter
from typing import Literal, get_args
from uuid import UUID

from app.safety.vita_delivery import classify_output
from app.vita.contracts import NextStepKind

TEMPLATE_VERSION = "vita-proactive-v1"

ProactiveTrigger = Literal[
    "plan_idle", "streak_risk", "measure_due", "checkin_wrap", "welcome_back"
]
ProactiveLanguage = Literal["es", "en"]

TRIGGERS: tuple[ProactiveTrigger, ...] = get_args(ProactiveTrigger)
LANGUAGES: tuple[ProactiveLanguage, ...] = get_args(ProactiveLanguage)

# Marcadores que siempre se pueden rellenar (cadena vacía si falta el nombre).
_ALWAYS_AVAILABLE = frozenset({"name", "name_comma"})

# Frase del siguiente paso por tipo. `None` = no se sugiere en un mensaje proactivo:
# medicación y suplementos rozan la indicación clínica (AWA-167) y sugerir un check-in
# justo después de cerrarlo no aporta nada.
NEXT_STEP_PHRASES: dict[ProactiveLanguage, dict[NextStepKind, str | None]] = {
    "es": {
        "log_medication": None,
        "log_supplement": None,
        "complete_assessment": "completar tu evaluación pendiente",
        "log_weight": "registrar tu peso",
        "complete_checkin": None,
        "log_meal": "registrar tu comida de hoy",
        "open_podcast": "escuchar el episodio de tu programa",
        "open_exercise": "abrir la actividad de hoy",
        "review_vitals_task": "revisar tu tarea de signos vitales",
    },
    "en": {
        "log_medication": None,
        "log_supplement": None,
        "complete_assessment": "finish your pending assessment",
        "log_weight": "log your weight",
        "complete_checkin": None,
        "log_meal": "log today's meal",
        "open_podcast": "listen to your program's episode",
        "open_exercise": "open today's activity",
        "review_vitals_task": "review your vitals task",
    },
}


@dataclass(frozen=True, slots=True)
class ProactiveTemplate:
    """Variante cerrada de un disparador en un idioma."""

    variant_id: str
    text: str

    @property
    def placeholders(self) -> frozenset[str]:
        return frozenset(name for _, name, _, _ in Formatter().parse(self.text) if name)

    @property
    def requires(self) -> frozenset[str]:
        """Variables obligatorias para poder usar esta variante."""
        return self.placeholders - _ALWAYS_AVAILABLE


CATALOG: dict[tuple[ProactiveTrigger, ProactiveLanguage], tuple[ProactiveTemplate, ...]] = {
    ("plan_idle", "es"): (
        ProactiveTemplate(
            "plan_idle.es.1",
            "Hola{name}, tu día del plan sigue abierto. ¿Te ayudo a elegir el primer paso?",
        ),
        ProactiveTemplate(
            "plan_idle.es.2",
            "Hola{name}, hoy todavía no hay pasos registrados. "
            "Si quieres, buscamos juntos uno sencillo.",
        ),
        ProactiveTemplate(
            "plan_idle.es.3",
            "Hola{name}, aún queda día para avanzar. ¿Empezamos con un paso pequeño?",
        ),
    ),
    ("plan_idle", "en"): (
        ProactiveTemplate(
            "plan_idle.en.1",
            "Hi{name}, today's plan is still open. Want help picking the first step?",
        ),
        ProactiveTemplate(
            "plan_idle.en.2",
            "Hi{name}, no steps logged yet today. If you like, we can find an easy one together.",
        ),
        ProactiveTemplate(
            "plan_idle.en.3",
            "Hi{name}, there's still time today. Shall we start with one small step?",
        ),
    ),
    ("streak_risk", "es"): (
        ProactiveTemplate(
            "streak_risk.es.1",
            "Tu racha va en {streak}. Un paso hoy la mantiene viva. ¿Lo hacemos?",
        ),
        ProactiveTemplate(
            "streak_risk.es.2",
            "Hola{name}, llevas una racha de {streak}. Con un paso hoy sigue en pie.",
        ),
        ProactiveTemplate(
            "streak_risk.es.3",
            "Tu racha de {streak} sigue abierta hoy. ¿Damos un paso para cuidarla?",
        ),
    ),
    ("streak_risk", "en"): (
        ProactiveTemplate(
            "streak_risk.en.1",
            "Your streak is at {streak}. One step today keeps it going. Shall we?",
        ),
        ProactiveTemplate(
            "streak_risk.en.2",
            "Hi{name}, your streak stands at {streak}. One step today keeps it alive.",
        ),
        ProactiveTemplate(
            "streak_risk.en.3",
            "Your streak of {streak} is still open today. Want to take a step to keep it?",
        ),
    ),
    ("measure_due", "es"): (
        ProactiveTemplate(
            "measure_due.es.1",
            "Hace {since} que no registras tu peso. Si quieres, dímelo aquí y lo guardo.",
        ),
        ProactiveTemplate(
            "measure_due.es.2",
            "Hola{name}, tu último registro de peso fue hace {since}. "
            "Puedes decírmelo aquí cuando quieras.",
        ),
        ProactiveTemplate(
            "measure_due.es.3",
            "Hola{name}, tu registro de peso está pendiente. Si quieres, dímelo aquí y lo guardo.",
        ),
    ),
    ("measure_due", "en"): (
        ProactiveTemplate(
            "measure_due.en.1",
            "It's been {since} since your last weight entry. Tell me here and I'll save it.",
        ),
        ProactiveTemplate(
            "measure_due.en.2",
            "Hi{name}, your last weight entry was {since} ago. "
            "You can tell me here whenever you like.",
        ),
        ProactiveTemplate(
            "measure_due.en.3",
            "Hi{name}, your weight entry is pending. Tell me here and I'll save it.",
        ),
    ),
    ("checkin_wrap", "es"): (
        ProactiveTemplate(
            "checkin_wrap.es.1",
            "Gracias por tu check-in{name_comma}. Un siguiente paso posible: {next_step}.",
        ),
        ProactiveTemplate(
            "checkin_wrap.es.2",
            "Check-in listo, gracias{name_comma}. "
            "Si te apetece, lo siguiente podría ser {next_step}.",
        ),
        ProactiveTemplate(
            "checkin_wrap.es.3",
            "Gracias por tu check-in{name_comma}. Lo tengo guardado; seguimos cuando quieras.",
        ),
    ),
    ("checkin_wrap", "en"): (
        ProactiveTemplate(
            "checkin_wrap.en.1",
            "Thanks for checking in{name_comma}. One possible next step: {next_step}.",
        ),
        ProactiveTemplate(
            "checkin_wrap.en.2",
            "Check-in done, thanks{name_comma}. If you feel like it, next could be to {next_step}.",
        ),
        ProactiveTemplate(
            "checkin_wrap.en.3",
            "Thanks for checking in{name_comma}. It's saved; I'm here whenever you need me.",
        ),
    ),
    ("welcome_back", "es"): (
        ProactiveTemplate(
            "welcome_back.es.1",
            "Qué bueno verte de vuelta{name_comma}. Hace {since} que no hablábamos; "
            "hoy cuenta igual.",
        ),
        ProactiveTemplate(
            "welcome_back.es.2",
            "Hola de nuevo{name_comma}. Pasaron {since} y hoy retomamos sin prisa.",
        ),
        ProactiveTemplate(
            "welcome_back.es.3",
            "Qué bueno verte de vuelta{name_comma}. Hoy cuenta igual: un paso y seguimos.",
        ),
    ),
    ("welcome_back", "en"): (
        ProactiveTemplate(
            "welcome_back.en.1",
            "Good to see you back{name_comma}. It's been {since}; today counts just the same.",
        ),
        ProactiveTemplate(
            "welcome_back.en.2",
            "Welcome back{name_comma}. It's been {since}, and we pick up again with no rush.",
        ),
        ProactiveTemplate(
            "welcome_back.en.3",
            "Good to see you back{name_comma}. Today counts just the same: "
            "one step and we keep going.",
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class ProactiveVariablesInput:
    """Variables ya validadas en el borde (Pydantic) que admite el catálogo."""

    first_name: str | None = None
    streak_days: int | None = None
    days_since: int | None = None
    next_step_kind: NextStepKind | None = None


@dataclass(frozen=True, slots=True)
class ProactiveRender:
    """Resultado de componer un mensaje: `text` solo si pasó `classify_output`."""

    text: str | None
    variant_id: str | None
    reason: str | None
    template_version: str = TEMPLATE_VERSION

    @property
    def approved(self) -> bool:
        return self.text is not None and self.reason is None


def _days(value: int, language: ProactiveLanguage) -> str:
    if language == "es":
        return f"{value} día" if value == 1 else f"{value} días"
    return f"{value} day" if value == 1 else f"{value} days"


def _values(variables: ProactiveVariablesInput, language: ProactiveLanguage) -> dict[str, str]:
    name = (variables.first_name or "").strip()
    values = {
        "name": f" {name}" if name else "",
        "name_comma": f", {name}" if name else "",
    }
    if variables.streak_days is not None:
        values["streak"] = _days(variables.streak_days, language)
    if variables.days_since is not None:
        values["since"] = _days(variables.days_since, language)
    if variables.next_step_kind is not None:
        phrase = NEXT_STEP_PHRASES[language][variables.next_step_kind]
        if phrase:
            values["next_step"] = phrase
    return values


def select_template(
    trigger: ProactiveTrigger,
    language: ProactiveLanguage,
    event_id: UUID,
    available: frozenset[str],
) -> ProactiveTemplate | None:
    """Elige la variante de forma determinista por `event_id`.

    Entre las variantes cuyas variables están disponibles, se prefieren las que usan
    más datos (p. ej. con días concretos antes que la genérica). `None` si ninguna
    variante es componible con los datos recibidos.
    """
    usable = [t for t in CATALOG[(trigger, language)] if t.requires <= available]
    if not usable:
        return None
    richest = max(len(t.requires) for t in usable)
    candidates = [t for t in usable if len(t.requires) == richest]
    return candidates[event_id.int % len(candidates)]


def render_proactive(
    trigger: ProactiveTrigger,
    language: ProactiveLanguage,
    event_id: UUID,
    variables: ProactiveVariablesInput,
) -> ProactiveRender:
    """Compone el texto y lo somete a `classify_output`; nunca devuelve texto bloqueado."""
    values = _values(variables, language)
    template = select_template(trigger, language, event_id, frozenset(values) - _ALWAYS_AVAILABLE)
    if template is None:
        return ProactiveRender(text=None, variant_id=None, reason="missing_variables")
    text = template.text.format(**values)
    reason = classify_output(text)
    if reason is not None:
        return ProactiveRender(text=None, variant_id=template.variant_id, reason=reason)
    return ProactiveRender(text=text, variant_id=template.variant_id, reason=None)
