"""Esquema de estado global del grafo supervisor (LangGraph)."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """Estado compartido por todos los nodos del grafo supervisor.

    - `messages` usa el reducer `add_messages`: se acumula el historial y se
      deduplican mensajes por `id` (crucial para el checkpointer multi-turno).
    - `tools_used` usa `operator.add`: acumula tools ejecutadas en el turno.
    """

    # Mensaje crudo del usuario (entrada del grafo)
    input: str

    # Inicio del turno actual dentro del historial acumulado (telemetría por ejecución).
    turn_start_index: int
    tool_call_count: int
    tool_budget_exhausted: bool
    workout: dict[str, Any] | None
    record_topic: str | None
    context_agent: str
    turn_context_changed: bool
    app_actions: Annotated[list[dict[str, Any]], operator.add]
    data_sources: Annotated[list[dict[str, Any]], operator.add]

    # Historial de conversación (reducer: append + dedupe)
    messages: Annotated[list[AnyMessage], add_messages]

    # Resultado de los guardrails de entrada: {safe, reason, pattern, sanitized}
    guardrail: dict[str, Any]

    # Tools ejecutadas en el turno (reducer: acumula)
    tools_used: Annotated[list[str], operator.add]

    # Sugerencias de acción estructuradas emitidas por tools durante el turno
    # (p. ej. CTA de agenda de cita "Agenda tu cita aquí" para la app móvil;
    # reducer: acumula — ver app/tools/appointment.py)
    suggestions: Annotated[list[dict[str, Any]], operator.add]

    # Fuentes RAG usadas en el turno (metadata para auditoría)
    rag_sources: list[str]

    # Memoria de largo plazo del usuario inyectada al prompt (bloque de texto)
    memory_context: str

    # Experiencia aprendida del agente inyectada al prompt (patrones exitosos,
    # separados de la memoria del usuario — ver app/memory/adaptive.py)
    experience_context: str

    # Clase del modelo que atendió el turno (telemetría)
    provider: str

    # Clave del perfil de agente activo (ver app/agents/registry.py)
    agent: str
