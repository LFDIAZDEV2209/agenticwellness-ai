"""Endpoint interno de mensajes proactivos (inyección en el thread SIN LLM).

Permite que el "chat inicie la conversación" con mensajes predeterminados
(push notifications): el backend .NET inyecta un `AIMessage` en el historial
del thread de un usuario sin invocar al modelo — costo cero.

El historial real vive en el checkpointer de LangGraph (`AsyncPostgresSaver`,
schema `ai`), NO en `ai.messages` (esa tabla es solo la vista de negocio).
Por eso la inyección usa `graph.aupdate_state`, que aplica el reducer
`add_messages` del estado (acumula y deduplica por id) y persiste vía el
checkpointer. Nunca se llama a `graph.ainvoke` (eso invocaría al LLM).

Canal interno: requiere `X-Internal-Key` (solo el backend .NET lo conoce).

`/proactive/deliver` (Vita proactiva, corte 1): el backend ya decidió enviar; aquí
se compone el texto desde el catálogo versionado, se valida con `classify_output`
y se inyecta con metadatos `vita_proactive`. Idempotente por `event_id`: el id del
mensaje se deriva del evento y se comprueba en el propio thread (checkpointer), así
el servicio sigue sin estado entre instancias.
"""

import logging
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import AIMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.api.deps import get_graph
from app.api.routes.chat import _storage_thread_id
from app.api.security import require_internal_key
from app.core.config import get_settings
from app.vita.contracts import NextStepKind
from app.vita.proactive_templates import (
    TEMPLATE_VERSION,
    ProactiveLanguage,
    ProactiveTrigger,
    ProactiveVariablesInput,
    render_proactive,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/internal/agents",
    tags=["internal"],
    dependencies=[Depends(require_internal_key)],
)


class ProactiveMessageRequest(BaseModel):
    """Payload de inyección de un mensaje proactivo del bot."""

    user_id: str = Field(min_length=1)
    agent_type_id: str = "base"
    message: str = Field(min_length=1)
    # Si se omite, se usa un thread estable del usuario (p. ej. `proactive-{user_id}`).
    thread_id: str | None = None
    # Rol del mensaje inyectado: `bot` (AIMessage, visible en el historial)
    # o `system` (SystemMessage, invisible para la app pero presente en el
    # contexto del LLM — p. ej. resumen de un examen subido).
    role: Literal["bot", "system"] = Field(default="bot")


class ProactiveMessageResponse(BaseModel):
    thread_id: str
    message_id: str | None = None


@router.post("/proactive-message", response_model=ProactiveMessageResponse)
async def proactive_message(
    payload: ProactiveMessageRequest,
    graph=Depends(get_graph),
) -> ProactiveMessageResponse:
    """Inyecta un mensaje del bot en el historial de un thread SIN invocar al LLM.

    - Si `thread_id` viene, se usa tal cual; si no, se usa un thread estable
      (`proactive-{user_id}`) para que las notificaciones de un usuario
      compartan un único historial.
    - El config aísla el thread por `user_id` (misma clave de `_storage_thread_id`
      que en `/chat`), así un usuario jamás comparte historial con otro.
    - Solo se usa `aupdate_state` + el reducer `add_messages`; el checkpointer
      crea el thread si no existe y persiste el nuevo mensaje. Costo LLM: cero.
    """
    thread_id = payload.thread_id or f"proactive-{payload.user_id}"
    storage_thread_id = _storage_thread_id(payload.user_id, thread_id)
    config = {"configurable": {"thread_id": storage_thread_id}}

    # El mensaje recibe un id automático (uuid) al construirse; `add_messages`
    # lo agrega tal cual al estado (no hay duplicado previo en un thread nuevo).
    # `as_node="agent"` es obligatorio cuando el thread ya tiene checkpoints:
    # sin él, LangGraph no puede deducir qué nodo actualizó el estado y lanza
    # `InvalidUpdateError: Ambiguous update, specify as_node`.
    # `system` queda fuera del historial visible (ver `_visible_role`) pero sí
    # entra al contexto del LLM en los siguientes turnos.
    message = (
        SystemMessage(content=payload.message)
        if payload.role == "system"
        else AIMessage(content=payload.message)
    )

    try:
        await graph.aupdate_state(config, {"messages": [message]}, as_node="agent")
    except Exception as exc:
        logger.warning("Error inyectando mensaje proactivo: %s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Error inyectando mensaje proactivo",
        ) from exc

    # Devuelve el id real persistido (re-leyendo el estado) para trazabilidad.
    message_id = message.id
    try:
        snapshot = await graph.aget_state(config)
        messages = (snapshot.values or {}).get("messages", []) if snapshot else []
        if messages:
            message_id = getattr(messages[-1], "id", None) or message_id
    except Exception:
        logger.warning("No se pudo confirmar el id del mensaje proactivo")

    return ProactiveMessageResponse(thread_id=thread_id, message_id=message_id)


# --- Vita proactiva (corte 1) --------------------------------------------

VITA_PROACTIVE_KEY = "vita_proactive"

FirstName = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=40,
        # Solo letras con separadores simples: el nombre nunca transporta texto libre.
        pattern=r"^\p{L}+(?:[ '.\-]\p{L}+)*$",
    ),
]


class ProactiveVariables(BaseModel):
    """Variables no clínicas admitidas por las plantillas."""

    model_config = ConfigDict(extra="forbid")

    first_name: FirstName | None = None
    streak_days: int | None = Field(default=None, ge=1, le=999, strict=True)
    days_since: int | None = Field(default=None, ge=1, le=365, strict=True)
    next_step_kind: NextStepKind | None = None


class ProactiveDeliverRequest(BaseModel):
    """Evento proactivo ya aprobado por el presupuesto del backend."""

    model_config = ConfigDict(extra="forbid")

    event_id: UUID
    user_id: str = Field(min_length=1, max_length=128)
    trigger: ProactiveTrigger
    language: ProactiveLanguage
    variables: ProactiveVariables = Field(default_factory=ProactiveVariables)
    reason_code: str = Field(pattern=r"^[a-z0-9_.:-]{1,64}$")


class ProactiveDeliverResponse(BaseModel):
    decision: Literal["sent", "blocked", "duplicate"]
    message_id: str | None = None
    text: str | None = None
    reason: str | None = None
    template_version: str = TEMPLATE_VERSION


def require_vita_proactive_enabled() -> None:
    """Kill switch `VITA_PROACTIVE_ENABLED`: apagado → 503 antes de validar el cuerpo."""
    if not get_settings().vita_proactive_enabled:
        raise HTTPException(status_code=503, detail="Vita proactiva desactivada")


def proactive_message_id(event_id: UUID) -> str:
    """Id estable del mensaje: el mismo evento siempre produce el mismo id."""
    return f"vita-proactive-{event_id}"


def _log_decision(payload: ProactiveDeliverRequest, decision: str) -> None:
    # Sin PII: solo identificador del evento, disparador y decisión.
    logger.info(
        "vita_proactive event=%s trigger=%s decision=%s",
        payload.event_id,
        payload.trigger,
        decision,
    )


@router.post(
    "/proactive/deliver",
    response_model=ProactiveDeliverResponse,
    dependencies=[Depends(require_vita_proactive_enabled)],
)
async def deliver_proactive(
    payload: ProactiveDeliverRequest,
    graph=Depends(get_graph),
) -> ProactiveDeliverResponse:
    """Compone, valida e inyecta un mensaje proactivo de Vita SIN invocar al LLM.

    - `duplicate`: el thread ya contiene el mensaje de ese `event_id`; devuelve el
      mismo id y texto para que el backend reutilice el push sin reinyectar.
    - `blocked`: el render no pasó `classify_output` o faltan variables; no se escribe.
    - `sent`: `AIMessage` con `additional_kwargs.vita_proactive` en `proactive-{user}`.
    """
    thread_id = f"proactive-{payload.user_id}"
    config = {"configurable": {"thread_id": _storage_thread_id(payload.user_id, thread_id)}}
    message_id = proactive_message_id(payload.event_id)

    try:
        snapshot = await graph.aget_state(config)
    except Exception as exc:
        logger.warning("Error leyendo el thread proactivo: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Error leyendo el thread proactivo") from exc
    existing = next(
        (
            m
            for m in ((snapshot.values or {}).get("messages", []) if snapshot else [])
            if getattr(m, "id", None) == message_id
        ),
        None,
    )
    if existing is not None:
        _log_decision(payload, "duplicate")
        meta = existing.additional_kwargs.get(VITA_PROACTIVE_KEY, {})
        return ProactiveDeliverResponse(
            decision="duplicate",
            message_id=message_id,
            text=existing.content if isinstance(existing.content, str) else None,
            template_version=meta.get("template_version", TEMPLATE_VERSION),
        )

    variables = payload.variables
    rendered = render_proactive(
        payload.trigger,
        payload.language,
        payload.event_id,
        ProactiveVariablesInput(
            first_name=variables.first_name,
            streak_days=variables.streak_days,
            days_since=variables.days_since,
            next_step_kind=variables.next_step_kind,
        ),
    )
    if not rendered.approved:
        _log_decision(payload, "blocked")
        return ProactiveDeliverResponse(
            decision="blocked",
            reason=rendered.reason,
            template_version=rendered.template_version,
        )

    message = AIMessage(
        id=message_id,
        content=rendered.text,
        additional_kwargs={
            VITA_PROACTIVE_KEY: {
                "event_id": str(payload.event_id),
                "trigger": payload.trigger,
                "topic": payload.trigger,
                "reason_code": payload.reason_code,
                "language": payload.language,
                "template_version": rendered.template_version,
                "variant_id": rendered.variant_id,
            }
        },
    )
    try:
        await graph.aupdate_state(config, {"messages": [message]}, as_node="agent")
    except Exception as exc:
        logger.warning("Error inyectando mensaje de Vita proactiva: %s", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Error inyectando mensaje de Vita proactiva",
        ) from exc

    _log_decision(payload, "sent")
    return ProactiveDeliverResponse(
        decision="sent",
        message_id=message_id,
        text=rendered.text,
        template_version=rendered.template_version,
    )
