"""Resolver una toma por nombre solo con la lectura autorizada del mismo turno."""

import json
import re
from difflib import SequenceMatcher
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import ValidationError

from app.vita.contracts import MedicationDose, MedicationsRecord, RecordReadResult
from app.vita.routing import normalize


def named_intake(text: str) -> str | None:
    """Una toma realizada. No admite preguntas, negaciones, cantidades ni instrucciones."""
    match = re.fullmatch(
        r"(?:(?:ya )?(?:me )?tome (?:mi |la |el )?(?:pastilla|medicamento|dosis) (?:de )?"
        r"|(?:registra|anota) (?:mi |la )?toma de "
        r"|i (?:just )?took (?:my )?(?:pill|medication|dose) (?:of )?"
        r"|log my dose of )([a-z]{3,40}(?:[ -][a-z]{3,20})?)[.!]?",
        normalize(text.strip()),
    )
    if not match or match[1].split()[0] in {
        "pendiente",
        "rescate",
        "manana",
        "ayer",
        "hoy",
        "today",
        "prn",
    }:
        return None
    if set(match[1].split()) & {"not", "sin", "and", "con", "mas", "del", "no", "dos"}:
        return None
    return match[1]


def _sounds(name: str) -> str:
    folded = name.replace(" ", "").replace("-", "")
    return folded.replace("ph", "f").replace("v", "b").replace("z", "s")


def resolve_dose(fragment: str, read: ToolMessage) -> tuple[str, MedicationDose] | None:
    if read.name != "get_my_medications" or read.status != "success":
        return None
    if not isinstance(read.content, str):
        return None
    try:
        result = RecordReadResult.model_validate_json(read.content)
    except ValidationError:
        return None
    if result.status != "ok" or not isinstance(result.data, MedicationsRecord):
        return None
    candidates = []
    for item in result.data.treatments:
        if item.start_date > result.data.local_date or (
            item.end_date and item.end_date < result.data.local_date
        ):
            continue
        key = normalize(item.name)
        if not re.fullmatch("[a-z]{3,40}(?:[ -][a-z]{3,20})?", key):
            continue
        # También cuentan las colisiones con tratamientos sin toma pendiente.
        score = SequenceMatcher(None, _sounds(key), _sounds(fragment)).ratio()
        if score >= 0.75:
            candidates.append((score, item))
    if len(candidates) != 1:
        return None
    score, item = candidates[0]
    key = normalize(item.name)
    if key != fragment and (
        min(len(fragment), len(key)) < 7
        or score < 0.87
        or _sounds(key)[:2] != _sounds(fragment)[:2]
    ):
        return None
    pending = [d for d in item.doses if d.status == "pending"]
    if len(pending) != 1 or not pending[0].dose_id:
        return None
    return item.name, pending[0]


def _request(tool: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": f"dose-{uuid4()}"}])


def plan_named_dose(
    report: str, turn: list[BaseMessage], names: set[str], language: str
) -> AIMessage | str | None:
    """Usar solo el resultado de la herramienta del titular. Nunca confirmar aquí."""
    from langchain_core.messages import HumanMessage

    from app.vita.actions import proposal_actions

    fragment = named_intake(report)
    if not fragment or not turn:
        return None
    last = turn[-1]
    if isinstance(last, HumanMessage) and {"get_my_medications", "record_medication_dose"} <= names:
        return _request("get_my_medications", {})
    if not isinstance(last, ToolMessage):
        return None
    if last.name == "get_my_medications" and "record_medication_dose" in names:
        matched = resolve_dose(fragment, last)
        if not matched:
            return (
                "Which medication and scheduled time do you mean?"
                if language == "en"
                else "¿Qué medicamento tomaste y a qué hora estaba programado?"
            )
        _, dose = matched
        return _request(
            "record_medication_dose",
            {
                "dose_id": str(dose.dose_id),
                "scheduled_at": dose.scheduled_at.isoformat(),
                "status": "taken",
            },
        )
    if last.name != "record_medication_dose":
        return None
    actions = proposal_actions(turn, language)
    if (
        len(actions) != 1
        or actions[0]["kind"] != last.name
        or actions[0]["requiresAdditionalConfirmation"]
    ):
        return None
    read = next(
        (
            m
            for m in reversed(turn)
            if isinstance(m, ToolMessage) and m.name == "get_my_medications"
        ),
        None,
    )
    matched = resolve_dose(fragment, read) if read else None
    if not matched:
        return None
    label, dose = matched
    data = json.loads(last.content)["data"]
    if data.get("doseId") != str(dose.dose_id) or data.get("status") != "taken":
        return None
    return f"Log your dose of {label}?" if language == "en" else f"¿Registro tu toma de {label}?"
