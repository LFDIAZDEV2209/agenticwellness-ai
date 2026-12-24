"""Tools de captura confirmada de Vita (KAN-70). Ver `app/vita/capture.py` para el contrato.

Las tools `record_*` solo PROPONEN. `confirm_capture` es la única que escribe y exige
propuestas del turno anterior más una confirmación explícita del paciente en el mensaje
actual. Ninguna acepta `userId`, `patientId`, canal ni `turnId` como argumento.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from langchain_core.tools import BaseTool, StructuredTool, tool
from langgraph.config import get_config
from langgraph.prebuilt import InjectedState
from pydantic import ValidationError

from app.vita.capture import (
    CHECKIN_TOOL,
    CLOSE_DAY_TOOL,
    CONFIRM_TOOL,
    EXERCISE_TOOL,
    MEAL_TOOL,
    MEASUREMENT_TOOL,
    MEDICATION_TOOL,
    PRN_TOOL,
    SNOOZE_TOOL,
    STEP_TOOL,
    SYMPTOM_TOOL,
    WATER_TOOL,
    CaptureArguments,
    CheckinArguments,
    DayArguments,
    ExerciseArguments,
    FoodMention,
    MealArguments,
    MeasurementArguments,
    MedicationDoseArguments,
    PrnArguments,
    ProtocolStepArguments,
    SnoozeArguments,
    SymptomArguments,
    WaterArguments,
    backend_payload,
    capture_channel,
    capture_turn_id,
    confirmation_text,
    explicit_confirmation,
    observed_at,
    owner_id,
    pending_artifact,
    previous_turn_proposals,
    turn_base,
)
from app.vita.client import post_capture, reminder_target

# Margen bajo el deadline del nodo de tools (3 s por defecto): la tool responde con su
# propio resultado y conserva la propuesta pendiente en lugar de ser cancelada.
_PROPOSE_TIMEOUT = 2.5
_CONFIRM_TIMEOUT = 2.5
_RETRYABLE = frozenset({"tool_timeout", "vita_capture_unavailable"})

ToolResult = tuple[str, dict[str, Any] | None]


def _result(payload: dict[str, Any], artifact: dict[str, Any] | None = None) -> ToolResult:
    return json.dumps(payload, ensure_ascii=False, default=str), artifact


def _failure(code: str, **details: str) -> ToolResult:
    return _result(
        {
            **details,
            "status": "unavailable",
            "code": code,
            "saved": False,
            "message": (
                "No se guardó nada. Pregunta solo qué alimento era. No pidas gramos ni "
                "lo cambies por otro."
                if code == "vita_capture_unknown_food"
                else "No se guardó nada. Explica el motivo al paciente sin inventar datos."
            ),
        }
    )


def _sent_foods(arguments: CaptureArguments) -> list[dict[str, Any]]:
    """Alimentos de la propuesta, para corregirla sin repetirlos. No van al modelo."""
    foods = getattr(arguments, "foods", None) or []
    return [food.model_dump() for food in foods]


async def _propose(
    name: str, schema: type[CaptureArguments], arguments: dict[str, Any]
) -> ToolResult:
    try:
        parsed = schema.model_validate(arguments)
    except ValidationError:
        return _failure("invalid_capture_arguments")
    configurable = get_config().get("configurable", {})
    user_id, base = owner_id(configurable), turn_base(configurable)
    if user_id is None or base is None:
        return _failure("vita_identity_required")
    when = observed_at(parsed)
    if when is None:
        return _failure("vita_capture_invalid_date")
    payload = backend_payload(name, parsed)
    if isinstance(parsed, MealArguments) and parsed.photo:
        picture = getattr(configurable.get("vita_attachments"), "meal_photo", None)
        if not picture or capture_channel(configurable) != "vita_chat":
            return _failure("vita_capture_photo_required")
        mime, content = picture
        payload["estimate"] = {
            "contentType": mime,
            "photo": base64.b64encode(content).decode("ascii"),
        }
    # El momento explícito forma parte del contenido; «ahora» no, para que el
    # reintento del mismo mensaje conserve su turnId.
    explicit_when = getattr(parsed, "observed_at", None)
    identity = {**payload, "observedAt": explicit_when.isoformat()} if explicit_when else payload
    channel = capture_channel(configurable)
    turn_id = capture_turn_id(base, name, identity)
    ok, response = await post_capture(
        "propose",
        user_id,
        {
            "tool": name,
            "channel": channel,
            "turnId": turn_id,
            "observedAt": when.isoformat(),
            **payload,
        },
        17.0 if "estimate" in payload else _PROPOSE_TIMEOUT,
    )
    if not ok:
        return _failure(str(response))
    token, expires = response.get("token"), response.get("expiresAt")
    if not isinstance(token, str) or not token or not isinstance(expires, str):
        return _failure("vita_capture_unavailable")
    unusual = bool(response.get("requiresAdditionalConfirmation"))
    data = response.get("data")
    if name == PRN_TOOL and isinstance(data, dict):
        data = {k: data[k] for k in ("tool", "prnName", "observedAt") if k in data}
    # Food labels are for the confirmation card. Keep free text from photo
    # recognition out of both the proposal and confirmation model prompts.
    meal_fields = {}
    if name == MEAL_TOOL:
        program = (data or {}).get("program") or {}
        meal = dict(program.get("meal") or payload["meal"])
        items = meal.pop("items", None)
        meal_fields = {"meal": meal}
        if items:
            meal_fields["meal_items"] = items
            data = {**data, "program": {**program, "meal": meal}}
    return _result(
        {
            "status": "proposed",
            "saved": False,
            "tool": name,
            "data": data,
            "expires_at": expires,
            "requires_additional_confirmation": unusual,
            "instruction": (
                "Nothing is saved yet. Summarize these exact values and ask the patient to "
                "confirm explicitly (yes/no). Call confirm_capture only in the NEXT turn, after "
                "the patient replies."
                + (
                    " The value is unusual: ask for an additional explicit confirmation."
                    if unusual
                    else ""
                )
            ),
        },
        pending_artifact(
            [
                {
                    "tool": name,
                    "token": token,
                    **(
                        {"pilot_session": configurable["voice_session_id"]}
                        if configurable.get("pilot_screen")
                        else {}
                    ),
                    **meal_fields,
                    **({"foods": foods} if (foods := _sent_foods(parsed)) else {}),
                    "channel": channel,
                    "turn_id": turn_id,
                    "expires_at": expires,
                    "requires_additional_confirmation": unusual,
                }
            ]
        ),
    )


def _propose_tool(name: str, schema: type[CaptureArguments], description: str) -> StructuredTool:
    async def propose(**arguments: Any) -> ToolResult:
        return await _propose(name, schema, arguments)

    return StructuredTool.from_function(
        coroutine=propose,
        name=name,
        description=description,
        args_schema=schema,
        response_format="content_and_artifact",
    )


record_measurement = _propose_tool(
    MEASUREMENT_TOOL,
    MeasurementArguments,
    "Propone registrar una medición que el paciente reporta (peso, pulso, presión, "
    "saturación, temperatura). NO guarda: devuelve una propuesta que el paciente debe "
    "confirmar / Propose recording a patient-reported measurement; nothing is saved yet.",
)
record_medication_dose = _propose_tool(
    MEDICATION_TOOL,
    MedicationDoseArguments,
    "Propone marcar una toma del día como tomada u omitida. Usa dose_id y scheduled_at de "
    "get_my_medications. NO guarda hasta que el paciente confirme / Propose a dose update.",
)


def _portions(meal_code, foods, state, configurable):
    """Cantidades dichas o estimadas por código. El modelo solo identifica los alimentos."""
    from app.vita.portions import revise_meal, said_portion
    from app.vita.routing import normalize

    text = configurable.get("voice_capture_order") or confirmation_text(state, configurable)
    pending = previous_turn_proposals(
        list(state.get("messages", ())), int(state.get("turn_start_index", 0))
    )
    if revised := revise_meal(pending, confirmation_text(state, configurable)):
        return revised
    before = [
        food
        for proposal in pending
        if (proposal.get("meal") or {}).get("mealCode") == meal_code
        for food in proposal.get("foods") or []
    ]
    result = []
    for food in foods:
        portion = said_portion(food.name, text)
        kept = next((old for old in before if normalize(old["name"]) == normalize(food.name)), None)
        if portion is None and kept is None:
            return _failure("vita_capture_food_not_said")
        row = portion._asdict() if portion else kept
        if row["grams"] is None:
            return _failure("vita_capture_unknown_food", food=row["name"])
        result.append(row)
    return meal_code, result


@tool(MEAL_TOOL, response_format="content_and_artifact")
async def record_meal(
    meal_code: Literal["des", "alm", "mer", "cen"],
    state: Annotated[dict, InjectedState],
    foods: list[FoodMention] | None = None,
    photo: bool = False,
    calories: float | None = None,
    protein_g: float | None = None,
    carbs_g: float | None = None,
    fat_g: float | None = None,
    fiber_g: float | None = None,
    observed_at: datetime | None = None,
) -> ToolResult:
    """Propón desayuno (des), almuerzo (alm), merienda (mer) o cena (cen).
    Usa foods con cada alimento que dijo la persona, con sus palabras. Los gramos solo si
    los dijo: si faltan, omítelos y no los pidas, el servidor estima una porción normal.
    No añadas alimentos. Pregunta solo qué comió o en qué comida, si falta. Usa photo para
    una foto adjunta solicitada. Nunca calcules macros.
    Los nutrientes directos solo pueden provenir del paciente. No guarda la comida.
    """
    from app.vita.routing import normalize

    text = normalize(confirmation_text(state, get_config().get("configurable", {})))
    nutrients = {
        "calories": calories,
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
        "fiber_g": fiber_g,
    }
    if foods is not None or photo:
        if (photo and foods is not None) or any(v is not None for v in nutrients.values()):
            return _failure("vita_capture_ambiguous_meal")
        if photo and (
            not re.search(r"\b(?:foto|imagen|photo|picture|image)\b", text)
            or not re.search(
                r"\b(?:analiza|estima|registra|anota|log|record|estimate|analyze)\b", text
            )
            or re.search(r"\b(?:no|not|never|nunca|don't)\b", text)
        ):
            return _failure("vita_capture_photo_required")
        if foods is not None:
            resolved = _portions(
                meal_code, foods, state, get_config().get("configurable", {})
            )
            if not isinstance(resolved[1], list):
                return resolved
            meal_code, foods = resolved
    return await _propose(
        MEAL_TOOL,
        MealArguments,
        {
            "meal_code": meal_code,
            "foods": foods,
            "photo": photo,
            "observed_at": observed_at,
            **nutrients,
        },
    )


@tool(SYMPTOM_TOOL, response_format="content_and_artifact")
async def record_symptom(
    symptom: str,
    severity: Literal["mild", "moderate", "severe"],
    state: Annotated[dict, InjectedState],
) -> ToolResult:
    """Propón el síntoma literal del paciente. Pide la intensidad. Nunca diagnostiques."""
    from app.vita.routing import normalize

    text = normalize(confirmation_text(state, get_config().get("configurable", {})))
    levels = {
        "mild": "leve|mild",
        "moderate": "moderad[oa]|moderate",
        "severe": "intens[oa]|sever[oa]|severe",
    }
    matches = [level for level, words in levels.items() if re.search(rf"\b(?:{words})\b", text)]
    from app.vita.capture import headache_followup

    previous = state["messages"][: state.get("turn_start_index", 0)]
    followup = headache_followup(previous, text)
    if matches != [severity] or (
        normalize(symptom.strip()) not in text
        and followup != {"symptom": symptom, "severity": severity}
    ):
        return _failure("ask_for_symptom_and_severity")
    return await _propose(
        SYMPTOM_TOOL, SymptomArguments, {"symptom": symptom, "severity": severity}
    )


@tool(PRN_TOOL, response_format="content_and_artifact")
async def record_prn_dose(name: str, state: Annotated[dict, InjectedState]) -> ToolResult:
    """Propón una toma a demanda ya realizada ahora. Usa el nombre literal que declaró
    el paciente. No sugieras medicamentos, cantidades ni horarios. Reported PRN intake only.
    """
    from app.vita.routing import normalize

    text = normalize(confirmation_text(state, get_config().get("configurable", {})))
    from app.vita.routing import headache_intake

    report = headache_intake(confirmation_text(state, get_config().get("configurable", {})))
    if report and normalize(report) == normalize(name.strip()):
        return await _propose(PRN_TOOL, PrnArguments, {"name": report})
    label = re.escape(normalize(name.strip()))
    if not label or not re.fullmatch(
        rf"(?:(?:registra|anota|record|log) (?:que )?)?"
        rf"(?:(?:ya )?(?:me )?tome (?:mi )?{label} (?:a demanda|prn)|"
        rf"(?:ya )?(?:me )?tome (?:mi )?(?:medicamento )?(?:a demanda|prn) {label}|"
        rf"i (?:just )?took (?:my )?(?:prn {label}|{label} as needed))[.!]?",
        text.strip(),
    ):
        return _failure("prn_explicit_report_required")
    return await _propose(PRN_TOOL, PrnArguments, {"name": name.strip()})


@tool(SNOOZE_TOOL, response_format="content_and_artifact")
async def snooze_dose(
    snooze_minutes: Literal[15, 30, 60],
    state: Annotated[dict, InjectedState],
    dose_id: UUID | None = None,
    scheduled_at: datetime | None = None,
) -> ToolResult:
    """Propón posponer un aviso 15, 30 o 60 minutos sin cambiar dosis. Para una toma
    específica usa doseId y scheduledAt de la misma toma de get_my_medications.
    """
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    from app.vita.routing import reminder_minutes

    config = get_config().get("configurable", {})
    text = confirmation_text(state, config)
    minutes = reminder_minutes(text)
    if minutes:
        user = owner_id(config)
        if not user or minutes != snooze_minutes:
            return _failure("ask_for_snooze_minutes")
        target = await reminder_target(user)
        if not target:
            return _failure("reminder_unavailable")
        try:
            zone = ZoneInfo(target.time_zone)
        except (ValueError, ZoneInfoNotFoundError):
            return _failure("reminder_unavailable")
        if target.state != "pending":
            when = target.snoozed_until if target.state == "snoozed" else target.next_at
            return _result(
                {
                    "status": target.state,
                    "saved": False,
                    "local": when.astimezone(zone).isoformat()
                    if when and when > target.as_of
                    else None,
                    "today": target.as_of.astimezone(zone).date().isoformat(),
                }
            )
        if not target.dose_id or not target.scheduled_at or target.scheduled_at > target.as_of:
            return _failure("reminder_unavailable")
        content, artifact = await _propose(
            SNOOZE_TOOL,
            SnoozeArguments,
            {
                "dose_id": target.dose_id,
                "scheduled_at": target.scheduled_at,
                "snooze_minutes": minutes,
            },
        )
        result = json.loads(content)
        result["local"] = target.scheduled_at.astimezone(zone).isoformat()
        return _result(result, artifact)
    if not re.search(
        r"\b(?:posp[oó]n(?:er)?|aplaza(?:r)?|snooze|postpone)\b", text, re.I
    ) or re.findall(r"\b(15|30|60)\s*(?:min(?:utos|utes)?|m)?\b", text) != [str(snooze_minutes)]:
        return _failure("ask_for_snooze_minutes")
    return await _propose(
        SNOOZE_TOOL,
        SnoozeArguments,
        {"dose_id": dose_id, "scheduled_at": scheduled_at, "snooze_minutes": snooze_minutes},
    )


def matches_day_report(text: str, values: dict) -> bool:
    from app.vita.routing import normalize

    text = normalize(text)
    if not re.search(r"\b(?:cierra|cierre|cerrar|close|check-in)\b", text):
        return False
    if re.search(r"\b(?:ayer|manana|yesterday|tomorrow|no cierres|don't|do not)\b", text):
        return False
    for label, key in (
        ("adherencia|adherence", "adherence_percent"),
        ("sueno|dormi|sleep|slept", "sleep_hours"),
        ("energia|energy", "energy"),
        ("dolor|pain", "pain"),
    ):
        matches = re.findall(rf"\b(?:{label})\s*[:=]?\s*(\d+(?:[.,]\d+)?)\b", text)
        if len(matches) != 1 or float(matches[0].replace(",", ".")) != values[key]:
            return False
    exercise = re.findall(r"\b(?:ejercicio|exercise)\s*[:=]?\s*(si|yes|no)\b", text)
    if len(exercise) != 1 or (exercise[0] != "no") != values["completed_exercise"]:
        return False
    stated = re.search(r"\b(?:sintomas|symptoms)\s*[:=]?\s*(.+)$", text)
    if not stated:
        return False
    aliases = {
        "dizziness": "mareo",
        "hunger": "hambre",
        "fatigue": "fatiga",
        "insomnia": "insomnio",
        "nausea": "nauseas",
    }
    reported = stated[1].strip(" .!")
    actual = (
        []
        if reported in {"ninguno", "none", "no"}
        else [aliases.get(name, name) for name in re.split(r"\s*(?:,|\by\b|\band\b)\s*", reported)]
    )
    return sorted(actual) == sorted(values["symptoms"])


@tool(CLOSE_DAY_TOOL, response_format="content_and_artifact")
async def close_day(
    adherence_percent: float,
    sleep_hours: float,
    energy: int,
    pain: int,
    completed_exercise: bool,
    symptoms: list[Literal["mareo", "hambre", "fatiga", "insomnio", "nauseas"]],
    state: Annotated[dict, InjectedState],
) -> ToolResult:
    """Propón el cierre de hoy. Solicita en un solo mensaje adherencia %, horas de sueño,
    energía 1-5, dolor 0-10, ejercicio sí/no y síntomas o ninguno. Nunca infieras datos.
    """
    text = confirmation_text(state, get_config().get("configurable", {}))
    values = {
        "adherence_percent": adherence_percent,
        "sleep_hours": sleep_hours,
        "energy": energy,
        "pain": pain,
        "completed_exercise": completed_exercise,
        "symptoms": symptoms,
    }
    if not matches_day_report(text, values):
        return _failure("ask_for_complete_day_report")
    return await _propose(CLOSE_DAY_TOOL, DayArguments, values)


complete_exercise = _propose_tool(
    EXERCISE_TOOL,
    ExerciseArguments,
    "Propón registrar la sesión del Motor que la persona dice haber completado hoy o ayer. "
    "No inventes una sesión, una duración ni un cierre. Pide confirmación.",
)
complete_protocol_step = _propose_tool(
    STEP_TOOL,
    ProtocolStepArguments,
    "Propón el paso realizado de hoy. Para marcar signos vitales del protocolo usa vitals "
    "sin pedir mediciones. Alimentación es diet y cofre es chest. "
    "Usa record_checkin para ánimo de 1 a 5 y "
    "complete_exercise para ejercicio. No completa ni cierra nada por sí sola.",
)
record_water = _propose_tool(
    WATER_TOOL,
    WaterArguments,
    "Propone sumar agua. Un vaso de la app equivale a 250 ml. Confirma siempre la cantidad. "
    "Propose logging additional water, 250 ml per standard glass. Never set a goal.",
)
record_checkin = _propose_tool(
    CHECKIN_TOOL,
    CheckinArguments,
    "Propone registrar el check-in de ánimo del día (1 a 5). NO guarda / Propose a mood "
    "check-in; nothing is saved until the patient confirms.",
)


async def _confirm_one(user_id: str, proposal: dict[str, Any], unusual: bool) -> dict[str, Any]:
    body = {
        "token": proposal["token"],
        "channel": proposal["channel"],
        "turnId": proposal["turn_id"],
        "confirmed": True,
        "confirmedUnusual": unusual and proposal.get("requires_additional_confirmation"),
    }
    ok, response = await post_capture("confirm", user_id, body, _CONFIRM_TIMEOUT)
    if not ok and response in _RETRYABLE:
        # No se sabe si se guardó. La misma propuesta devuelve el mismo recibo, sin duplicar.
        ok, response = await post_capture("confirm", user_id, body, _CONFIRM_TIMEOUT)
    if ok:
        return {
            "tool": proposal["tool"],
            "status": "recorded",
            "receipt_id": response.get("receiptId"),
            **({"data": {"program": {"meal": proposal["meal"]}}} if proposal.get("meal") else {}),
            "entity_type": response.get("entityType"),
        }
    return {"tool": proposal["tool"], "status": "failed", "code": str(response)}


@tool(CONFIRM_TOOL, response_format="content_and_artifact")
async def confirm_capture(
    confirmed: bool,
    state: Annotated[dict, InjectedState],
    confirmed_unusual: bool = False,
) -> ToolResult:
    """Confirma o descarta las capturas propuestas en el turno anterior. Úsala SOLO cuando
    el paciente acaba de responder sí o no a esa propuesta; nunca en el mismo turno de la
    propuesta. Confirm or discard the captures proposed in the previous turn.

    Args:
        confirmed: true si el paciente confirmó explícitamente; false si lo rechazó.
        confirmed_unusual: true solo si se pidió confirmación adicional y el paciente la dio.
    """
    configurable = get_config().get("configurable", {})
    proposals = previous_turn_proposals(
        list(state.get("messages", ())), int(state.get("turn_start_index", 0))
    )
    if not proposals:
        return _failure("vita_capture_no_pending_proposal")
    if not confirmed:
        return _result({"status": "cancelled", "saved": False})
    user_id = owner_id(configurable)
    channel = capture_channel(configurable)
    if user_id is None or any(p.get("channel") != channel for p in proposals):
        return _failure("vita_capture_turn_mismatch")
    if not explicit_confirmation(confirmation_text(state, configurable)):
        # El modelo no puede sustituir el «sí» del paciente. La propuesta sigue vigente.
        return _result(
            {
                "status": "needs_confirmation",
                "code": "vita_capture_explicit_confirmation_required",
                "saved": False,
                "message": "Pide al paciente un sí o no explícito.",
            },
            pending_artifact(proposals),
        )
    if configurable.get("pilot_required") or any(p.get("pilot_session") for p in proposals):
        from hashlib import sha256

        if len(proposals) > 1 and configurable.get("pilot_batch") and channel == "vita_voice":
            # El único escritor del lote es el dispositivo, también cuando el titular dice sí.
            # No lanzar una segunda serie de confirmaciones en paralelo desde el modelo.
            if any(
                not p.get("pilot_session")
                or p["pilot_session"] != configurable.get("voice_session_id")
                for p in proposals
            ):
                return _failure("vita_capture_turn_mismatch")
            return _result({
                "status": "device_receipts_required", "saved": False,
                "message": "El dispositivo verifica cada recibo. No anuncies registros guardados.",
            })
        if len(proposals) != 1:
            return _failure("vita_capture_individual_confirmation_required")
        proposal = proposals[0]
        if proposal.get("pilot_session"):
            digest = sha256(proposal["token"].encode()).hexdigest()
            if (
                configurable.get("pilot_ready") != digest
                or configurable.get("voice_session_id") != proposal["pilot_session"]
            ):
                return _failure("vita_capture_summary_not_delivered")
        # El modelo no puede certificar por sí solo una segunda respuesta humana.
        confirmed_unusual = proposal.get("first_decision") is True
        proposals = [{**proposal, "first_decision": True}]
    if any(p.get("requires_additional_confirmation") for p in proposals) and not confirmed_unusual:
        return _result(
            {
                "status": "needs_confirmation",
                "code": "vita_capture_additional_confirmation_required",
                "saved": False,
            },
            pending_artifact(proposals),
        )
    outcomes = await asyncio.gather(
        *(_confirm_one(user_id, proposal, confirmed_unusual) for proposal in proposals)
    )
    # Solo un fallo transitorio conserva la propuesta: el siguiente «sí» reintenta con
    # el mismo token/turnId y BACK devuelve el mismo recibo (sin duplicar).
    retry = [
        proposal
        for proposal, outcome in zip(proposals, outcomes, strict=True)
        if outcome.get("code") in _RETRYABLE
    ]
    return _result(
        {
            "status": "recorded" if all(o["status"] == "recorded" for o in outcomes) else "partial",
            "saved": any(o["status"] == "recorded" for o in outcomes),
            "results": outcomes,
        },
        pending_artifact(retry),
    )


VITA_CAPTURE_TOOLS: tuple[BaseTool, ...] = (
    record_measurement,
    record_medication_dose,
    record_prn_dose,
    record_meal,
    snooze_dose,
    record_symptom,
    close_day,
    complete_exercise,
    complete_protocol_step,
    record_water,
    record_checkin,
    confirm_capture,
)
