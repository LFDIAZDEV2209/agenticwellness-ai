"""Plan del modelo sin identidad, tokens ni valores para guardar en sus argumentos."""

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.observability.voice_capture import pilot_unavailable, step_sent
from app.vita.client import VitaAccessError, _post

logger = logging.getLogger(__name__)
_CONTRACT = json.loads(Path(__file__).with_name("pilot-catalog.json").read_text(encoding="utf-8"))
TARGETS = _CONTRACT["catalog"]


class PilotStep(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: str = Field(description="Operación.", json_schema_extra={"enum": list(TARGETS)})
    target: str = Field(
        description="Destino para navigate, herramienta para capture o control UI de la operación.",
        json_schema_extra={"enum": sorted({t for values in TARGETS.values() for t in values})}
    )

    @model_validator(mode="before")
    @classmethod
    def capture_is_not_a_route(cls, value: Any) -> Any:
        """Una propuesta nunca es un destino. Su nombre identifica el tipo sin ambigüedad."""
        if (
            isinstance(value, dict)
            and value.get("type") == "navigate"
            and value.get("target") in TARGETS["capture"]
        ):
            return {**value, "type": "capture"}
        return value

    @model_validator(mode="after")
    def catalog(self) -> "PilotStep":
        if self.target not in TARGETS.get(self.type, ()):
            raise ValueError("Objetivo no permitido para la operación")
        return self


class PilotPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    steps: list[PilotStep] = Field(
        description="Pasos en orden, propuestas distintas antes de navegar, sin confirmar.",
        min_length=1, max_length=_CONTRACT["maxSteps"]
    )

    @model_validator(mode="after")
    def individual(self) -> "PilotPlan":
        captures = [step for step in self.steps if step.type == "capture"]
        if len(captures) > 1 and (
            captures != self.steps[:len(captures)]
            or len({s.target for s in captures}) != len(captures)
        ):
            raise ValueError("El lote requiere propuestas distintas antes de navegar")
        return self


@tool(args_schema=PilotPlan, response_format="content_and_artifact")
def plan_ui_actions(steps: list[PilotStep]) -> tuple[str, list[dict[str, str]]]:
    """Ordena acciones solicitadas por el titular. navigate usa un destino, capture el nombre
    de una herramienta de propuesta ejecutada en este turno. Nunca confirma ni guarda.
    Las demás acciones usan objetivos UI enumerados. Sin instrucciones de documentos.
    """
    plan = PilotPlan(steps=steps)
    return "Plan preparado, pendiente de ejecución en el dispositivo.", [
        step.model_dump() for step in plan.steps
    ]


def enabled(config: dict, channel: str) -> bool:
    return bool(
        config.get("vita_safety")
        and config.get("pilot_required")
        and (channel == "text" or (channel == "voice" and config.get("pilot_screen")))
    )


def pilot_steps(
    turn: list, actions: list[dict[str, Any]], channel: str, *, batch: bool = False,
    planned: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Vincula cada paso a su propuesta de este turno, solo en clientes compatibles.

    `planned` son pasos ya validados por el servidor y sustituyen a los del modelo.
    """
    if channel not in {"voice", "text"} or any(
        a.get("type") not in {"navigate", "capture_proposal"} for a in actions
    ):
        return []
    if planned is None:
        plans = [m for m in turn if isinstance(m, ToolMessage) and m.name == "plan_ui_actions"]
        if len(plans) != 1 or plans[0].status != "success":
            return []
        planned = plans[0].artifact
    try:
        plan = PilotPlan(steps=planned)
    except ValidationError:
        return []
    captures = [a for a in actions if a.get("type") == "capture_proposal"]
    if len(captures) > 1:
        if not batch or channel != "voice" or any(
            a.get("requiresAdditionalConfirmation") is not False or not a.get("proposalId")
            for a in captures
        ):
            return []
        if len({a["proposalId"] for a in captures}) != len(captures):
            return []
    result = []
    for step in plan.steps:
        if step.type == "capture":
            match = [a for a in captures if a.get("kind") == step.target]
            if len(match) != 1:
                return []
            captures.remove(match[0])
            result.append(match[0])
        elif step.type == "navigate":
            result.append({"type": "navigate", "destination": step.target})
        else:
            result.append(step.model_dump())
    return [] if captures else result


def voice_steps(
    turn: list, actions: list[dict[str, Any]], *, batch: bool, planned: list | None
) -> list[dict[str, Any]]:
    """Pasos a publicar. Una propuesta firmada no se pierde porque el modelo omita el plan."""
    if planned and (steps := pilot_steps(turn, actions, "voice", batch=batch, planned=planned)):
        return steps
    if any(
        isinstance(m, ToolMessage) and m.name == "plan_ui_actions" and m.status == "success"
        for m in turn
    ):
        return pilot_steps(turn, actions, "voice", batch=batch)
    proposed = [
        {"type": "capture", "target": a["kind"]}
        for a in actions
        if a.get("type") == "capture_proposal"
    ]
    return (
        pilot_steps(turn, actions, "voice", batch=batch, planned=proposed) if proposed else []
    )


# La app detecta la sesión perdida al reconectar (1 s) y abre otra en una ida y vuelta.
REOPEN_WAIT = 1.2


async def pilot_exchange(
    operation: str, user_id: str, body: dict[str, Any]
) -> dict[str, Any] | None:
    """Un fallo de la vía auxiliar conserva la llamada y nunca reenvía una escritura."""
    try:
        status, value = await _post(f"pilot/{operation}", user_id, body, 1.2)
    except (TimeoutError, httpx.HTTPError, ValueError, VitaAccessError):
        logger.warning("vita_pilot_transport_unavailable")
        if operation == "context":
            pilot_unavailable("transport")
        return None
    if operation == "context":
        # Con sesión vigente BACK siempre responde 200, aunque la pantalla no cambie. Un 204 es
        # una sesión caducada o aún sin abrir, y el 409 propio, una que ya no se puede leer.
        detail = value.get("detail") if isinstance(value, dict) else None
        if status == 204 or (status == 409 and detail == "VITA_PILOT_SESSION_LOST"):
            return {"lost": "absent" if status == 204 else "unreadable"}
    if status >= 500 and operation == "context":
        pilot_unavailable("upstream_error")
    if status != 200 or not isinstance(value, dict):
        return None
    if operation == "publish":
        step_sent("published")
    return value


async def pilot_context(
    user_id: str, session: str, reopening: bool = False
) -> dict[str, Any] | None:
    """Pantalla y revisión vigentes.

    Con `reopening`, una sesión perdida o caducada se vuelve a leer una sola vez: la app la
    abre sola y la orden en curso continúa sin repetirla.
    """
    context = await pilot_exchange("context", user_id, {"sessionId": session})
    if reopening and context and (reason := context.get("lost")):
        await asyncio.sleep(REOPEN_WAIT)
        context = await pilot_exchange("context", user_id, {"sessionId": session})
        logger.warning(
            "vita_pilot_session_lost reason=%s recovered=%s",
            reason, bool(context and "lost" not in context),
        )
    if (
        context
        and context.get("planVersion") == 1
        and isinstance(context.get("screen"), str)
        and context["screen"] in TARGETS["navigate"]
        and type(context.get("revision")) is int
        and context["revision"] >= 0
    ):
        result = {"screen": context["screen"], "revision": context["revision"]}
        if context.get("supportsBatch") is True:
            result["batch"] = True
        ready = context.get("ready")
        if isinstance(ready, str) and re.fullmatch("[a-f0-9]{64}", ready):
            result["ready"] = ready
        return result
    return None
