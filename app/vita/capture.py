"""Captura confirmada de Vita (KAN-70): contrato, identidad del turno y gate de confirmación.

Flujo en dos fases, idéntico en chat, voz y WhatsApp:

1. Una tool `record_*` pide a BACK una **propuesta** firmada (AES-GCM, 5 min). No escribe.
   El token viaja solo en el `artifact` del ToolMessage (checkpointer), nunca en el texto
   que ve el modelo.
2. `confirm_capture` escribe **solo** si hay propuestas del turno inmediatamente anterior
   y el mensaje actual del paciente es una confirmación explícita (regla determinista, no
   decisión del modelo). BACK valida token, dueño, canal y `turnId`; el recibo
   `(patient, channel, turn_id, tool)` hace idempotente el reintento.

La identidad (`user_id`) y el canal salen del `configurable` del turno autenticado por BACK,
nunca de los argumentos de la tool ni del texto.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.tools.policy import Channel, resolve_channel
from app.vita.routing import headache_intake, normalize

MEASUREMENT_TOOL = "record_measurement"
PRN_TOOL = "record_prn_dose"
MEDICATION_TOOL = "record_medication_dose"
MEAL_TOOL = "record_meal"
CLOSE_DAY_TOOL = "close_day"
EXERCISE_TOOL = "complete_exercise"
STEP_TOOL = "complete_protocol_step"
SYMPTOM_TOOL = "record_symptom"
SNOOZE_TOOL = "snooze_dose"
WATER_TOOL = "record_water"
CHECKIN_TOOL = "record_checkin"
CONFIRM_TOOL = "confirm_capture"
CAPTURE_PROPOSE_TOOLS = (
    MEASUREMENT_TOOL,
    MEDICATION_TOOL,
    PRN_TOOL,
    MEAL_TOOL,
    CHECKIN_TOOL,
    WATER_TOOL,
    CLOSE_DAY_TOOL,
    EXERCISE_TOOL,
    STEP_TOOL,
    SYMPTOM_TOOL,
    SNOOZE_TOOL,
)
VITA_CAPTURE_TOOL_NAMES = frozenset({*CAPTURE_PROPOSE_TOOLS, CONFIRM_TOOL})

# Canal del harness → procedencia canónica del backend (`VitaCaptureRules.IsChannel`).
CHANNEL_SOURCES: Mapping[Channel, str] = {
    "text": "vita_chat",
    "voice": "vita_voice",
    "whatsapp": "vita_whatsapp",
}
PENDING_ARTIFACT = "vita_capture_pending"
OTHER_CALL_POLICY = (
    "Esta es una llamada nueva. Las confirmaciones que Vita pidió en conversaciones anteriores "
    "ya no se pueden responder aquí: no las retomes ni afirmes si ese dato se guardó. "
    "Atiende solo lo que la persona diga en esta llamada."
)
MAX_PENDING = 3
MAX_TURN_ID = 256  # `VitaCaptureRules.IsTurnId`


class CaptureArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MeasurementArguments(CaptureArguments):
    metric_code: Literal[
        "weight", "heart_rate", "systolic_bp", "diastolic_bp", "o2_saturation", "temperature_c"
    ] = Field(description="Métrica canónica. La presión se registra como dos mediciones.")
    value: float = Field(gt=0, le=1000, description="Valor tal como lo dijo el paciente.")
    unit_code: Literal["kg", "bpm", "mmhg", "pct", "celsius"] = Field(
        description="weight=kg, heart_rate=bpm, *_bp=mmhg, o2_saturation=pct, "
        "temperature_c=celsius. Nunca conviertas unidades: si dio otra, pregunta."
    )
    observed_at: AwareDatetime | None = Field(
        default=None, description="Momento de la toma con zona horaria; omítelo si fue ahora."
    )
    supersedes_id: UUID | None = Field(
        default=None, description="ID de una medición propia previa que corrige, si aplica."
    )


class MedicationDoseArguments(CaptureArguments):
    dose_id: UUID = Field(description="ID de la toma del día devuelto por get_my_medications.")
    scheduled_at: AwareDatetime = Field(description="Hora programada exacta de esa toma.")
    status: Literal["taken", "omitted"]
    observed_at: AwareDatetime | None = None


class PrnArguments(CaptureArguments):
    name: str = Field(min_length=1, max_length=150)


class FoodMention(CaptureArguments):
    """Alimento que nombró la persona. Es todo lo que el modelo puede aportar."""

    name: str = Field(min_length=1, max_length=100, description="Palabras de la persona.")
    grams: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=5000,
        description="Solo si la persona dijo gramos. Si no, omítelos: el servidor los estima.",
    )


class FoodPortion(FoodMention):
    """Porción que el servidor resolvió, con lo estimado distinguido de lo dicho."""

    grams: int = Field(strict=True, ge=1, le=5000)
    estimated: bool = False
    key: str | None = Field(default=None, max_length=100)


class MealArguments(CaptureArguments):
    foods: list[FoodPortion] | None = Field(default=None, min_length=1, max_length=12)
    photo: bool = False
    meal_code: Literal["des", "alm", "mer", "cen"] = Field(
        description="des=desayuno, alm=almuerzo, mer=merienda, cen=cena."
    )
    calories: float | None = Field(default=None, ge=0, le=10_000)
    protein_g: float | None = Field(default=None, ge=0, le=1_000)
    carbs_g: float | None = Field(default=None, ge=0, le=1_000)
    fat_g: float | None = Field(default=None, ge=0, le=1_000)
    fiber_g: float | None = Field(default=None, ge=0, le=1_000)
    observed_at: AwareDatetime | None = None


class SymptomArguments(CaptureArguments):
    symptom: str = Field(min_length=1, max_length=200)
    severity: Literal["mild", "moderate", "severe"]
    observed_at: AwareDatetime | None = None


class SnoozeArguments(CaptureArguments):
    dose_id: UUID
    scheduled_at: AwareDatetime
    snooze_minutes: Literal[15, 30, 60]


class DayArguments(CaptureArguments):
    adherence_percent: float = Field(ge=0, le=100)
    sleep_hours: float = Field(ge=0, le=24)
    energy: int = Field(strict=True, ge=1, le=5)
    pain: int = Field(strict=True, ge=0, le=10)
    completed_exercise: bool = Field(strict=True)
    symptoms: list[Literal["mareo", "hambre", "fatiga", "insomnio", "nauseas"]] = Field(
        max_length=5
    )


class ExerciseArguments(CaptureArguments):
    when: Literal["today", "yesterday"]


class ProtocolStepArguments(CaptureArguments):
    step: Literal["vitals", "diet", "chest"]


class WaterArguments(CaptureArguments):
    amount_ml: int = Field(
        strict=True,
        ge=1,
        le=5000,
        description="Cantidad adicional en ml. Un vaso estándar de la app son 250 ml.",
    )
    observed_at: AwareDatetime | None = None


class CheckinArguments(CaptureArguments):
    mood_score: int = Field(ge=1, le=5, description="Ánimo del día de 1 (muy mal) a 5 (muy bien).")
    observed_at: AwareDatetime | None = None


class ConfirmArguments(CaptureArguments):
    confirmed: bool = Field(
        description="true solo si el paciente acaba de confirmar; false si lo rechazó."
    )
    confirmed_unusual: bool = Field(
        default=False,
        description="true solo si la propuesta pedía confirmación adicional y el paciente la dio.",
    )


def backend_payload(tool: str, arguments: CaptureArguments) -> dict[str, Any]:
    """Cuerpo `ProposeVitaCaptureRequest` (camelCase) sin `channel`, `turnId` ni `observedAt`."""
    data = arguments.model_dump(mode="json", exclude_none=True, exclude={"observed_at"})
    if tool == MEASUREMENT_TOOL:
        return {
            "metricCode": data["metric_code"],
            "value": data["value"],
            "unitCode": data["unit_code"],
            **({"supersedesId": data["supersedes_id"]} if "supersedes_id" in data else {}),
        }
    if tool == PRN_TOOL:
        return {"prnName": data["name"]}
    if tool == MEDICATION_TOOL:
        return {
            "doseId": data["dose_id"],
            "scheduledAt": data["scheduled_at"],
            "status": data["status"],
        }
    if tool == MEAL_TOOL:
        names = {"protein_g": "proteinG", "carbs_g": "carbsG", "fat_g": "fatG", "fiber_g": "fiberG"}
        meal = {"mealCode": data.pop("meal_code")}
        foods = data.pop("foods", None)
        photo = data.pop("photo")
        if foods or photo:
            return {"meal": meal, "estimate": {"foods": foods} if foods else {}}
        meal.update({names.get(key, key): value for key, value in data.items()})
        return {"meal": meal}
    if tool == SYMPTOM_TOOL:
        return data
    if tool == SNOOZE_TOOL:
        return {
            "doseId": data["dose_id"],
            "scheduledAt": data["scheduled_at"],
            "snoozeMinutes": data["snooze_minutes"],
        }
    if tool == CLOSE_DAY_TOOL:
        return {
            "closure": {
                "adherence": round(data["adherence_percent"] / 100, 4),
                "sleepHours": data["sleep_hours"],
                "energy": data["energy"],
                "pain": data["pain"],
                "completedExercise": data["completed_exercise"],
                "symptoms": data["symptoms"],
            }
        }
    if tool == EXERCISE_TOOL:
        return {"yesterday": data["when"] == "yesterday"}
    if tool == STEP_TOOL:
        return data
    if tool == WATER_TOOL:
        return {"meal": {"mealCode": "agua", "amountMl": data["amount_ml"]}}
    if tool == CHECKIN_TOOL:
        return {"moodScore": data["mood_score"]}
    raise ValueError(f"Tool de captura desconocida: {tool!r}")


def capture_channel(configurable: Mapping[str, Any]) -> str:
    return CHANNEL_SOURCES[resolve_channel(configurable)]


def owner_id(configurable: Mapping[str, Any]) -> str | None:
    try:
        owner = UUID(str(configurable.get("user_id")))
    except ValueError:
        return None
    return str(owner) if owner.int else None


def turn_base(configurable: Mapping[str, Any]) -> str | None:
    """ID estable del turno de origen: `wamid` (WhatsApp), mensaje de voz o ejecución (chat)."""
    channel = resolve_channel(configurable)
    if channel == "whatsapp":
        base = configurable.get("channel_message_id")
    elif channel == "voice":
        base = configurable.get("user_message_id")
    else:
        base = configurable.get("execution_id")
    return str(base) if base else None


def capture_turn_id(base: str, tool: str, payload: Mapping[str, Any]) -> str:
    """`turnId` determinista por turno y contenido.

    El recibo es único por `(paciente, canal, turnId, tool)`: dos mediciones del mismo
    turno (sistólica y diastólica) necesitan IDs distintos, y el reintento del mismo
    mensaje (p. ej. redelivery del `wamid`) debe producir el mismo ID para reutilizar
    el recibo. Si el ID de origen es largo o tiene controles, se resume con SHA-256.
    """
    canonical = json.dumps({"tool": tool, **payload}, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode()).hexdigest()[:16]
    turn_id = f"{base}:{digest}"
    if len(turn_id) > MAX_TURN_ID or turn_id != turn_id.strip() or _has_control(turn_id):
        turn_id = f"sha256:{hashlib.sha256(base.encode()).hexdigest()}:{digest}"
    return turn_id


def _has_control(value: str) -> bool:
    return any(ord(char) < 32 or 127 <= ord(char) < 160 for char in value)


def observed_at(arguments: CaptureArguments, now: datetime | None = None) -> datetime | None:
    """Momento de la toma; `None` si es futuro (BACK lo rechazaría igualmente)."""
    now = now or datetime.now(UTC)
    value = getattr(arguments, "observed_at", None) or now
    return None if value > now else value


# Confirmación explícita y breve. Cualquier cifra, negación o matiz exige una propuesta nueva.
_AFFIRM = re.compile(
    r"^(?:si|yes|yep|yeah|sure|ok|okay|vale|dale|claro|correcto|correct|exacto|exactly|"
    r"confirmo|confirmado|confirma|confirm|confirmed|de acuerdo|adelante|go ahead|asi es|"
    r"that'?s right|right|por supuesto|of course|registralo|guardalo|hazlo|do it|save it|"
    r"record it|please do)\b"
)
_HEDGE = re.compile(
    r"\b(?:no|not|nope|cancela|cancelar|cancel|espera|wait|todavia|aun no|don'?t|dont|"
    r"nunca|never|pero|but|cambia|change|corrige|correct it|actually|en realidad|mejor)\b"
)


def explicit_confirmation(text: str | None) -> bool:
    value = normalize(text or "").strip(" \t\n.,;:!¡?¿")
    if not value or len(value) > 60 or re.search(r"\d", value) or _HEDGE.search(value):
        return False
    return bool(_AFFIRM.match(value))


_BARE_WORD = re.compile(
    r"acuerdo|adelante|ahead|asi|claro|confirm|confirma|confirmado|confirmed|confirmo|"
    r"correct|correcto|course|dale|de|do|es|exactly|exacto|favor|go|gracias|guardalo|"
    r"hazlo|it|lo|of|ok|okay|please|por|record|registralo|right|s|save|si|supuesto|sure|"
    r"thank|thanks|that|thats|vale|vita|yeah|yep|yes|you"
)


def bare_confirmation(text: str | None) -> bool:
    """Subconjunto estricto de la regla explícita: un «sí» sin ninguna otra petición."""
    words = re.findall(r"\w+", normalize(text or ""))
    return explicit_confirmation(text) and all(_BARE_WORD.fullmatch(word) for word in words)


def confirmation_text(state: Mapping[str, Any], configurable: Mapping[str, Any]) -> str:
    """Mensaje actual del paciente; en voz, solo la última frase transcrita."""
    voice_text = configurable.get("voice_user_text")
    if resolve_channel(configurable) == "voice" and isinstance(voice_text, str):
        return voice_text
    return str(state.get("input") or "")


def pending_artifact(proposals: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    return {"kind": PENDING_ARTIFACT, "proposals": list(proposals)} if proposals else None


def _call_of(message: BaseMessage | None) -> str | None:
    """Llamada de voz del turno; None en chat y WhatsApp."""
    return message.additional_kwargs.get("voice_session_id") if message is not None else None


def other_call_proposal(messages: Sequence[BaseMessage], session: str | None) -> bool:
    """El hilo, común a voz y chat, conserva una propuesta de otra conversación."""
    call = session
    for message in messages:
        if isinstance(message, HumanMessage):
            call = _call_of(message)
        elif call != session and isinstance(message, ToolMessage):
            artifact = message.artifact
            if isinstance(artifact, dict) and artifact.get("kind") == PENDING_ARTIFACT:
                return True
    return False


def previous_turn_proposals(
    messages: Sequence[BaseMessage],
    turn_start_index: int,
    now: datetime | None = None,
    *,
    session: str | None = None,
) -> list[dict[str, Any]]:
    """Propuestas vigentes emitidas en el turno inmediatamente anterior.

    Solo el turno anterior: un «sí» varios turnos después no confirma algo que el
    paciente ya no tiene delante. Las propuestas del turno actual tampoco cuentan,
    así el modelo no puede proponer y confirmar sin respuesta del paciente. Tampoco
    cuentan las de otra llamada o canal, aunque compartan hilo y sigan vigentes: un «sí»
    responde a lo que se oyó en esta llamada. `session` solo hace falta sin turno actual.
    """
    now = now or datetime.now(UTC)
    prior = list(messages[: max(turn_start_index, 0)])
    starts = [index for index, message in enumerate(prior) if isinstance(message, HumanMessage)]
    if not starts:
        return []
    current = messages[turn_start_index] if 0 <= turn_start_index < len(messages) else None
    if isinstance(current, HumanMessage):
        session = _call_of(current)
    if _call_of(prior[starts[-1]]) != session:
        return []
    proposals: dict[str, dict[str, Any]] = {}
    for message in prior[starts[-1] + 1 :]:
        artifact = getattr(message, "artifact", None)
        if not (
            isinstance(message, ToolMessage)
            and message.name in VITA_CAPTURE_TOOL_NAMES
            and isinstance(artifact, dict)
            and artifact.get("kind") == PENDING_ARTIFACT
        ):
            continue
        for proposal in artifact.get("proposals", ()):
            try:
                expires = datetime.fromisoformat(str(proposal["expires_at"]))
            except (KeyError, ValueError):
                continue
            if expires.tzinfo is not None and expires > now:
                proposals[str(proposal["turn_id"])] = dict(proposal)
    return list(proposals.values())[-MAX_PENDING:]


def has_pending_proposals(
    state: Mapping[str, Any], session: str | None = None, current_id: str | None = None
) -> bool:
    """Propuestas del último turno persistido (para enrutar el «sí» al planificador).

    El proveedor puede repetir un turno mientras transcribe («Sí» y enseguida «Sí, confirmo»).
    `current_id` descarta el borrador de ese mismo turno: no es una respuesta anterior.
    """
    messages = list(state.get("messages", ()))
    if current_id:
        draft = next((i for i, m in enumerate(messages) if m.id == current_id), len(messages))
        messages = messages[:draft]
    return bool(previous_turn_proposals(messages, len(messages), session=session))


def headache_followup(messages, text):
    """Bind severity only to the immediately preceding, unmatched intake report."""
    if len(messages) < 3 or not isinstance(messages[-2], ToolMessage):
        return None
    tool = messages[-2]
    if tool.name != PRN_TOOL or not isinstance(tool.content, str):
        return None
    try:
        result = json.loads(tool.content)
    except ValueError:
        return None
    if not isinstance(result, dict) or result.get("code") != "vita_capture_prn_unavailable":
        return None
    prior = next((m.content for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    if not isinstance(prior, str) or not headache_intake(prior):
        return None
    match = re.fullmatch(
        r"(?:(?:si|yes)[, ]+)?(?:fue |era |it was )?"
        r"(leve|moderad[oa]|intens[oa]|mild|moderate|severe)[.!]?",
        normalize(text.strip()),
    )
    if not match:
        return None
    word = match[1]
    severity = (
        "mild" if word in {"leve", "mild"} else "moderate" if word.startswith("moder") else "severe"
    )
    return {
        "symptom": "headache" if prior.lower().strip().startswith("i ") else "dolor de cabeza",
        "severity": severity,
    }
