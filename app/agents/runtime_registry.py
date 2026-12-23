"""Registry de runtime multi-agente.

Compila y cachea el grafo LangGraph por tipo de agente (`agent_type_id`),
usando la configuración sincronizada por el backend en
`ai.agent_runtime_configs`. El cache se invalida cuando el backend activa
una versión nueva (endpoint interno `/internal/agents/sync-config`).

Aislamiento por conversación: cada ejecución pasa `configurable` con
`thread_id`, `user_id`, `patient_id` y `agent_instance_id` para que el
checkpointer y las tools aíslen el estado por usuario/paciente.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.knowledge_scope import resolve_knowledge_base_ids
from app.agents.prompts import VITA_AGENT_ADDENDUM
from app.agents.runtime_config import AgentRuntimeConfig
from app.core.config import get_settings
from app.db.models import AgentRuntimeConfig as AgentRuntimeConfigRow
from app.graph.graph import build_graph
from app.llm.factory import get_chat_model
from app.memory.checkpointer import get_checkpointer
from app.tools.registry import TOOLS_BY_NAME, legacy_tools, patient_tools
from app.tools.retrieval import make_retrieve_tool
from app.vita.capture import VITA_CAPTURE_TOOL_NAMES

logger = logging.getLogger(__name__)

# Tope de grafos cacheados por proceso (evita fuga de memoria si se crean
# muchos tipos de agente; el más antiguo se descarta).
_MAX_CACHED_GRAPHS = 128


class AgentRuntimeError(Exception):
    """Error de resolución/compilación del runtime de un agente."""


@dataclass(frozen=True)
class CompiledAgent:
    """Grafo compilado + metadatos de ejecución para un tipo de agente."""

    agent_type_id: str
    version_id: str
    graph: Any
    runtime_config: AgentRuntimeConfig
    configured_knowledge_base_ids: tuple[str, ...] = ()
    source_config: dict | None = None


class AgentRuntimeRegistry:
    """Compila y cachea grafos por tipo de agente (thread-safe)."""

    def __init__(
        self,
        model_factory: Callable[..., Any] | None = None,
        checkpointer_factory: Callable[[], Any] | None = None,
    ) -> None:
        """Args:
        model_factory: fábrica de modelos LLM (por defecto `get_chat_model`);
            inyectable en tests para usar un fake sin API key.
        checkpointer_factory: fábrica del checkpointer (por defecto
            `get_checkpointer` — async); inyectable en tests para usar
            `MemorySaver` sin Postgres.
        """
        self._model_factory = model_factory or get_chat_model
        self._checkpointer_factory = checkpointer_factory
        self._cache: dict[str, CompiledAgent] = {}
        self._lock = threading.Lock()

    def invalidate(self, agent_type_id: str) -> None:
        """Descarta el grafo cacheado (llamado al sincronizar una versión)."""
        with self._lock:
            removed = self._cache.pop(agent_type_id, None)
        if removed is not None:
            logger.info("Cache de runtime invalidado para agente %s", agent_type_id)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    async def get_agent(
        self,
        agent_type_id: str,
        session: AsyncSession,
    ) -> CompiledAgent:
        """Devuelve el agente compilado, cargándolo bajo demanda si no está cacheado.

        Raises:
            AgentRuntimeError: si el agente no está sincronizado (el backend
                aún no lo notificó) o su configuración es inválida.
        """
        # Revalidar activación/versión incluso con grafo cacheado. Una notificación
        # perdida no puede conservar un agente revocado indefinidamente.
        row = (
            await session.execute(
                select(AgentRuntimeConfigRow).where(
                    AgentRuntimeConfigRow.agent_type_id == agent_type_id,
                    AgentRuntimeConfigRow.is_active.is_(True),
                )
            )
        ).scalar_one_or_none()
        if row is None:
            self.invalidate(agent_type_id)
            raise AgentRuntimeError(f"Agente {agent_type_id} no sincronizado en el runtime")
        with self._lock:
            cached = self._cache.get(agent_type_id)
        if cached is not None and (
            cached.version_id != (row.version_id or "")
            or cached.source_config != AgentRuntimeConfig.model_validate(row.config).model_dump()
        ):
            cached = None
        if cached is not None:
            retrieval = cached.runtime_config.retrieval_config
            if retrieval.enabled:
                ids = await resolve_knowledge_base_ids(
                    session, agent_type_id, cached.configured_knowledge_base_ids
                )
                if ids != retrieval.knowledge_base_ids:
                    config = cached.runtime_config.model_copy(deep=True)
                    config.retrieval_config.knowledge_base_ids = ids
                    compiled = await self._compile(agent_type_id, cached.version_id, config)
                    compiled = replace(
                        compiled,
                        configured_knowledge_base_ids=cached.configured_knowledge_base_ids,
                        source_config=cached.source_config,
                    )
                    with self._lock:
                        self._cache[agent_type_id] = compiled
                    return compiled
            return cached

        return await self._load_and_compile(agent_type_id, session, row=row)

    async def _load_and_compile(
        self,
        agent_type_id: str,
        session: AsyncSession,
        row: AgentRuntimeConfigRow | None = None,
    ) -> CompiledAgent:
        row = (
            row
            or (
                await session.execute(
                    select(AgentRuntimeConfigRow).where(
                        AgentRuntimeConfigRow.agent_type_id == agent_type_id,
                        AgentRuntimeConfigRow.is_active.is_(True),
                    )
                )
            ).scalar_one_or_none()
        )

        if row is None:
            raise AgentRuntimeError(
                f"Agente {agent_type_id} no sincronizado en el runtime. "
                "Activa una versión desde el backend para precompilarlo."
            )

        runtime_config = AgentRuntimeConfig.model_validate(row.config)
        source_config = runtime_config.model_dump()
        configured_ids = tuple(runtime_config.retrieval_config.knowledge_base_ids)
        if runtime_config.retrieval_config.enabled:
            runtime_config.retrieval_config.knowledge_base_ids = await resolve_knowledge_base_ids(
                session, agent_type_id, configured_ids
            )
        compiled = await self._compile(agent_type_id, row.version_id or "", runtime_config)
        compiled = replace(
            compiled, configured_knowledge_base_ids=configured_ids, source_config=source_config
        )

        with self._lock:
            if len(self._cache) >= _MAX_CACHED_GRAPHS:
                # Descarta la entrada más antigua (inserción ordenada).
                oldest = next(iter(self._cache))
                del self._cache[oldest]
                logger.info("Cache de runtime lleno; descartado agente %s", oldest)
            self._cache[agent_type_id] = compiled

        logger.info(
            "Runtime compilado para agente %s (versión %s)",
            agent_type_id,
            compiled.version_id,
        )
        return compiled

    async def _compile(
        self,
        agent_type_id: str,
        version_id: str,
        runtime_config: AgentRuntimeConfig,
        prepare_tools: list[str] | None = None,
        final_after_tools: bool = False,
        allow_patient_rag: bool = False,
        patient_retrieval: bool = False,
        allow_capture: bool = False,
        record_topic: str | None = None,
    ) -> CompiledAgent:
        """Construye el grafo con los overrides del agente (provider/model/tools)."""
        try:
            options: dict[str, Any] = {
                "provider": runtime_config.provider,
                "model": runtime_config.model,
                "max_tokens": runtime_config.max_tokens,
            }
            # Un override null del catálogo sigue heredando la configuración global.
            if runtime_config.temperature is not None:
                options["temperature"] = runtime_config.temperature
            model = self._model_factory(**options)
        except Exception as exc:
            raise AgentRuntimeError(
                f"Configuración LLM inválida para agente {agent_type_id}: {exc}"
            ) from exc

        tools = self._select_tools(runtime_config.tools, agent_type_id, allow_capture=allow_capture)

        # RAG: si el agente tiene retrieval habilitado Y IDs resueltos, se le
        # inyecta la tool de recuperación limitada a sus KBs (aislamiento entre
        # agentes). `enabled` sin KBs no agrega la tool: un retriever sin filtro
        # recuperaría chunks de KBs ajenas o inactivas.
        retrieval = runtime_config.retrieval_config
        kb_ids = retrieval.knowledge_base_ids if retrieval.enabled else []
        if allow_patient_rag:
            tools.append(make_retrieve_tool(kb_ids, retrieval.top_k, allow_patient=True))
        elif kb_ids:
            tools.append(
                make_retrieve_tool(
                    knowledge_base_ids=retrieval.knowledge_base_ids,
                    top_k=retrieval.top_k,
                )
            )

        graph = build_graph(
            model=model,
            system_prompt=runtime_config.effective_system_prompt(),
            tools=tools,
            max_tool_calls=runtime_config.max_tool_calls,
            tool_timeout_seconds=runtime_config.tool_timeout_seconds,
            prepare_tools=prepare_tools,
            final_after_tools=final_after_tools,
            retrieval_scope="patient" if patient_retrieval else "program",
            record_topic=record_topic,
            enable_memory=runtime_config.memory_config.enabled,
            checkpointer=(
                await get_checkpointer()
                if self._checkpointer_factory is None
                else self._checkpointer_factory()
            ),
        )

        return CompiledAgent(
            agent_type_id=agent_type_id,
            version_id=version_id,
            graph=graph,
            runtime_config=runtime_config,
        )

    def _select_tools(
        self, names: list[str], agent_type_id: str, *, allow_capture: bool = False
    ) -> list[Any]:
        """Vacío hereda solo capacidades legadas; valida nombres explícitos.

        Las tools de captura (escritura clínica) solo las concede el overlay Vita tras
        autorizar el turno; una config ERP que las liste no las activa por sí sola.
        """
        if not names:
            return legacy_tools(include_patient=True)

        selected = []
        for name in names:
            if name in VITA_CAPTURE_TOOL_NAMES and not allow_capture:
                continue
            tool = TOOLS_BY_NAME.get(name)
            if tool is None:
                raise AgentRuntimeError(
                    f"Tool '{name}' desconocida para agente {agent_type_id}. "
                    f"Disponibles: {sorted(TOOLS_BY_NAME)}"
                )
            selected.append(tool)
        return patient_tools(selected)

    async def with_vita_reads(
        self,
        compiled: CompiledAgent,
        *,
        channel: str = "text",
        scope: str | None = None,
        prepare_personal_read: bool = False,
        plan_record: bool = False,
        ground_knowledge: bool = False,
        global_knowledge_base_ids: list[str] | None = None,
        allow_patient_rag: bool = False,
        patient_retrieval: bool = False,
        allow_capture: bool = False,
        record_topic: str | None = None,
    ) -> CompiledAgent:
        """Overlay explícito SOLO tras autorización Vita; no cambia la config ERP.

        La política de código concede las lecturas de Vita al paciente autenticado.
        Metadata de routing no puede añadir herramientas, escrituras ni KBs.
        """
        from app.tools.vita import VITA_READ_TOOL_NAMES

        config = compiled.runtime_config.model_copy(deep=True)
        # La voz prioriza latencia: usa el modelo rápido y omite temperature
        # (los modelos con thinking de Anthropic la rechazan).
        if channel == "voice":
            settings = get_settings()
            config.max_tokens = settings.vita_voice_max_tokens
            voice_model = settings.vita_voice_model
            if voice_model:
                config.model = voice_model
                config.temperature = None
        elif channel == "text":
            settings = get_settings()
            if settings.vita_text_model:
                config.provider = "anthropic"
                config.model = settings.vita_text_model
                config.temperature = None
                config.max_tokens = max(config.max_tokens or 0, settings.vita_text_min_max_tokens)
        # Publicar una KB Global concede referencia común a Vita. Deshabilitar
        # RAG propio no concede sus documentos: el overlay solo añade Global.
        if not config.retrieval_config.enabled and global_knowledge_base_ids:
            config.retrieval_config.enabled = True
            config.retrieval_config.knowledge_base_ids = list(global_knowledge_base_ids)
        names = {t.name for t in self._select_tools(config.tools, compiled.agent_type_id)}
        if channel == "voice" and plan_record:
            names.discard("retrieve_knowledge")
            config.retrieval_config.enabled = False
            allow_patient_rag = False
        granted = VITA_READ_TOOL_NAMES | (VITA_CAPTURE_TOOL_NAMES if allow_capture else set())
        config.tools = sorted((names - {"get_patient_data"} - VITA_CAPTURE_TOOL_NAMES) | granted)
        prepare = None
        if patient_retrieval:
            prepare = ["retrieve_knowledge"]
        elif not plan_record and (prepare_personal_read or channel == "voice" or ground_knowledge):
            prepare = [f"get_my_{scope}"] if scope else []
            if (
                ground_knowledge
                and config.retrieval_config.enabled
                and config.retrieval_config.knowledge_base_ids
            ):
                prepare.append("retrieve_knowledge")
        # El prompt del ERP no conoce las lecturas de Vita; el addendum de código
        # garantiza que consulte los datos del paciente y que pueda orientar.
        config.prompt = "\n\n".join(filter(None, [config.prompt, VITA_AGENT_ADDENDUM]))
        # Sin lectura ni RAG que precargar se conserva el bucle de tools: en voz
        # el grafo final sin tools haría responder «no tengo acceso» al plan.
        prepare = prepare or None
        return await self._compile(
            compiled.agent_type_id,
            compiled.version_id,
            config,
            prepare_tools=prepare,
            final_after_tools=plan_record and channel == "voice",
            allow_patient_rag=allow_patient_rag,
            patient_retrieval=patient_retrieval,
            allow_capture=allow_capture,
            record_topic=record_topic,
        )


# Singleton del proceso: los endpoints internos invalidan y los de chat leen.
registry = AgentRuntimeRegistry()


def get_runtime_registry() -> AgentRuntimeRegistry:
    return registry
