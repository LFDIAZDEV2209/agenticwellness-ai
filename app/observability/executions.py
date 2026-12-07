"""Observabilidad: registro de ejecuciones del grafo en `ai.agent_executions`.

Registra agente, versión, proveedor, herramientas, fuentes del programa, tipo de
sugerencias, latencia y consumo. Las
claves del hilo y del usuario sirven únicamente a consultas internas y
feedback. El contenido del turno pertenece al historial autorizado.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime

from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AgentExecution
from app.llm.cost import SessionStats

logger = logging.getLogger(__name__)

# Bloque que la tool de retrieval inyecta al final de su resultado:
#   [FUENTES: [{"source": ..., "heading": ..., "score": ...}]]
# El bloque final envuelve el array JSON en `[FUENTES: ...]`.
_SOURCE_MARKER = "[FUENTES: "

_STATUS_RUNNING = "ejecutando"
_STATUS_OK = "completado"
_STATUS_ERROR = "error"


def extract_rag_sources(messages: list) -> list[dict]:
    """Extrae las fuentes RAG de los ToolMessages del turno.

    La tool `retrieve_knowledge` devuelve un bloque `[FUENTES: <json>]` al
    final de su resultado; aquí se parsea para registrarlo en la ejecución
    (el playground/monitoreo las muestra).
    """
    sources: list[dict] = []
    for msg in messages:
        if (
            not isinstance(msg, ToolMessage)
            or msg.name != "retrieve_knowledge"
            or msg.status == "error"
        ):
            continue
        content = getattr(msg, "content", "")
        if not isinstance(content, str):
            continue
        content = content.rstrip()
        _, marker, tail = content.rpartition("\n\n" + _SOURCE_MARKER)
        if not marker:
            if not content.startswith(_SOURCE_MARKER):
                continue
            tail = content[len(_SOURCE_MARKER) :]
        if tail.endswith("]"):
            try:
                parsed = json.loads(tail[:-1])
                if isinstance(parsed, list):
                    sources.extend(item for item in parsed if isinstance(item, dict))
            except (json.JSONDecodeError, TypeError):
                continue
    return sources


def _usage_stats(messages: list, model: str) -> tuple[int, int]:
    """Suma tokens de uso reportados por los AIMessages (usage_metadata)."""
    stats = SessionStats(model=model)
    for msg in messages:
        if isinstance(msg, AIMessage):
            stats.add_message(msg)
    return stats.input_tokens, stats.output_tokens


class ExecutionTracker:
    """Registra una ejecución del grafo en `ai.agent_executions` (best-effort)."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def start(
        self,
        *,
        thread_id: str,
        agent_type_id: str,
        version_id: str | None,
        agent_instance_id: str | None,
        user_id: str | None,
        provider: str | None,
        model: str | None,
    ) -> str:
        """Crea la fila de ejecución en estado `ejecutando`; devuelve su id."""
        execution_id = str(uuid.uuid4())
        execution = AgentExecution(
            id=execution_id,
            thread_id=thread_id,
            agent_type_id=agent_type_id or "base",
            version_id=version_id,
            agent_instance_id=agent_instance_id,
            user_id=user_id,
            status=_STATUS_RUNNING,
            input={
                "provider": provider,
                "model": model,
            },
            created_at=datetime.now(UTC),
        )
        self._session.add(execution)
        return execution_id

    async def complete(
        self,
        execution_id: str,
        *,
        result_state: dict,
        model: str | None,
        latency_ms: int,
        flow_trace: list[dict] | None = None,
    ) -> None:
        """Completa la ejecución con métricas del estado final del grafo.

        `flow_trace` (opcional): traza de nodos del stream (start/end con
        duración) para reproducir el flujo en la UI de visualización.
        """
        # Solo el turno que se está completando; el historial sigue intacto en
        # el checkpoint para el LLM, pero no debe inflar tokens/fuentes/latencia.
        messages = list(result_state.get("messages", []))[result_state.get("turn_start_index", 0) :]
        tokens_in, tokens_out = _usage_stats(messages, model or "unknown")
        execution = await self._session.get(AgentExecution, execution_id)
        if execution is None:
            return
        execution.status = _STATUS_OK
        output: dict = {
            "tools_used": result_state.get("tools_used", []),
            # Fuentes del programa (KB del agente); las del expediente quedan fuera.
            "rag_sources": [
                source
                for source in extract_rag_sources(messages)
                if source.get("origin") != "patient"
            ],
            # El motivo de la sugerencia lo redacta el modelo a partir del turno: solo
            # se conservan tipo y urgencia.
            "suggestions": [
                {"type": item.get("type"), "urgency": item.get("urgency")}
                for item in result_state.get("suggestions", [])
                if isinstance(item, dict)
            ],
            "provider": result_state.get("provider") or model,
            "model": model or result_state.get("provider"),
        }
        if flow_trace:
            output["flow_trace"] = flow_trace
        execution.output = output
        execution.tokens_in = tokens_in
        execution.tokens_out = tokens_out
        execution.latency_ms = latency_ms
        execution.ended_at = datetime.now(UTC)

    async def fail(
        self,
        execution_id: str,
        *,
        error: str,
        latency_ms: int,
    ) -> None:
        """Marca la ejecución como fallida con el mensaje de error."""
        execution = await self._session.get(AgentExecution, execution_id)
        if execution is None:
            return
        execution.status = _STATUS_ERROR
        execution.error = error
        execution.latency_ms = latency_ms
        execution.ended_at = datetime.now(UTC)


def _now_ms() -> int:
    return int(time.monotonic() * 1000)
