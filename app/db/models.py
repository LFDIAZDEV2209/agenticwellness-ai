"""Modelos SQLAlchemy del schema `ai` (AI Service).

Las tablas de dominio conviven en el mismo schema con las tablas internas del
checkpointer de LangGraph (`checkpoints`, `checkpoint_blobs`, ...). Los FKs
hacia el backend (`agents.*`, `auth."Users"`) se crean por SQL en la migración,
no en el modelo (los schemas `agents`/`auth` los gestiona otro servicio).
"""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

# El backend indexa con la extensión vector (pgvector) en el mismo Postgres.
EMBEDDING_DIMENSIONS = 1536  # text-embedding-3-small

SCHEMA = "ai"


def _uuid() -> Mapped[str]:
    """Columna UUID nativa con default en la base (evita generarlo en la app)."""
    return mapped_column(
        Uuid(as_uuid=False), primary_key=True, server_default=text("gen_random_uuid()")
    )


def _timestamptz(name: str, nullable: bool = False, default_now: bool = False) -> Mapped[datetime]:
    """Columna de timestamp con timezone."""
    return mapped_column(
        name,
        DateTime(timezone=True),
        nullable=nullable,
        server_default=text("now()") if default_now else None,
    )


class Thread(Base):
    """Conversación de un usuario con una instancia de agente."""

    __tablename__ = "threads"
    __table_args__ = (
        Index("ix_threads_agent_instance_id", "agent_instance_id"),
        Index("ix_threads_user_id", "user_id"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    agent_type_id: Mapped[str] = mapped_column(String(128), nullable=False)
    agent_instance_id: Mapped[str | None] = mapped_column(String(128))
    user_id: Mapped[str | None] = mapped_column(String(128))
    title: Mapped[str | None] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="activa")
    extra: Mapped[dict | None] = mapped_column("metadata", JSON)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)
    updated_at: Mapped[datetime | None] = _timestamptz("updated_at", nullable=True)
    last_message_at: Mapped[datetime | None] = _timestamptz("last_message_at", nullable=True)


class Message(Base):
    """Mensaje de una conversación. El checkpointer ya persiste el historial;
    esta tabla guarda una vista de negocio (para consultas/dashboard)."""

    __tablename__ = "messages"
    __table_args__ = (
        ForeignKeyConstraint(["thread_id"], ["ai.threads.id"], ondelete="CASCADE"),
        Index("ix_messages_thread_id_created_at", "thread_id", "created_at"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    thread_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tool_calls: Mapped[dict | None] = mapped_column(JSON)
    tool_results: Mapped[dict | None] = mapped_column(JSON)
    tokens_in: Mapped[int | None] = mapped_column(Integer)
    tokens_out: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)


class KnowledgeChunk(Base):
    """Chunk de documento indexado con embedding vectorial (pgvector)."""

    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        Index("ix_knowledge_chunks_knowledge_base_id", "knowledge_base_id"),
        Index("ix_knowledge_chunks_document_id", "document_id"),
        Index(
            "ix_knowledge_chunks_patient_status",
            "patient_id",
            "retrieval_status",
            postgresql_where=text("patient_id IS NOT NULL"),
        ),
        CheckConstraint(
            "(knowledge_base_id IS NULL) <> (patient_id IS NULL)",
            name="ck_knowledge_chunks_scope",
        ),
        CheckConstraint(
            "retrieval_status IN ('active', 'archived', 'deleted', 'disabled')",
            name="ck_knowledge_chunks_retrieval_status",
        ),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    document_id: Mapped[str] = mapped_column(String(36), nullable=False)
    knowledge_base_id: Mapped[str | None] = mapped_column(String(36))
    patient_id: Mapped[str | None] = mapped_column(Uuid(as_uuid=False))
    retrieval_status: Mapped[str] = mapped_column(String(16), server_default=text("'active'"))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIMENSIONS), nullable=False)
    extra: Mapped[dict | None] = mapped_column("metadata", JSON)
    chunk_index: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)


class AgentMemory(Base):
    """Memoria de largo plazo de un usuario/instancia (perfil, preferencias,
    hechos clínicos confirmados). Categorizada y con relevancia."""

    __tablename__ = "agent_memories"
    __table_args__ = (
        Index("ix_agent_memories_agent_instance_id", "agent_instance_id"),
        Index("ix_agent_memories_user_id_agent_type_id", "user_id", "agent_type_id"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    agent_instance_id: Mapped[str | None] = mapped_column(String(128))
    user_id: Mapped[str | None] = mapped_column(String(128))
    agent_type_id: Mapped[str] = mapped_column(String(128), nullable=False)
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    source: Mapped[str] = mapped_column(String(20), nullable=False, default="chat")
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)
    updated_at: Mapped[datetime | None] = _timestamptz("updated_at", nullable=True)
    last_accessed_at: Mapped[datetime | None] = _timestamptz("last_accessed_at", nullable=True)


class AgentExperience(Base):
    """Memoria adaptativa: patrones de interacción que se repiten con éxito.
    Permite acelerar respuestas conocidas sin re-razonar cada vez."""

    __tablename__ = "agent_experiences"
    __table_args__ = (
        Index("ix_agent_experiences_agent_type_id", "agent_type_id"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    agent_type_id: Mapped[str] = mapped_column(String(128), nullable=False)
    version_id: Mapped[str | None] = mapped_column(String(128))
    trigger_pattern: Mapped[str] = mapped_column(Text, nullable=False)
    response_pattern: Mapped[str] = mapped_column(Text, nullable=False)
    outcome: Mapped[str] = mapped_column(String(20), nullable=False, default="success")
    success_rating: Mapped[float] = mapped_column(Float, default=0.5)
    recurrence_count: Mapped[int] = mapped_column(Integer, default=0)
    last_used_at: Mapped[datetime | None] = _timestamptz("last_used_at", nullable=True)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)


class AgentFeedback(Base):
    """Feedback explícito del usuario sobre una ejecución/respuesta."""

    __tablename__ = "agent_feedback"
    __table_args__ = (
        Index("ix_agent_feedback_execution_id", "execution_id"),
        Index("ix_agent_feedback_created_at", "created_at"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    execution_id: Mapped[str | None] = mapped_column(String(64))
    thread_id: Mapped[str | None] = mapped_column(String(128))
    user_id: Mapped[str | None] = mapped_column(String(128))
    rating: Mapped[int] = mapped_column(Integer, nullable=False)
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)


class AgentEvaluation(Base):
    """Evaluación programática de una ejecución (heurística o LLM-as-judge)."""

    __tablename__ = "agent_evaluations"
    __table_args__ = (
        Index("ix_agent_evaluations_execution_id", "execution_id"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    execution_id: Mapped[str] = mapped_column(String(64), nullable=False)
    evaluator: Mapped[str] = mapped_column(String(20), nullable=False)
    metric: Mapped[str] = mapped_column(String(50), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    details: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)


class AgentExecution(Base):
    """Registro de una ejecución del grafo (observabilidad, costos, métricas)."""

    __tablename__ = "agent_executions"
    __table_args__ = (
        Index("ix_agent_executions_thread_id", "thread_id"),
        Index("ix_agent_executions_agent_type_id_created_at", "agent_type_id", "created_at"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    thread_id: Mapped[str | None] = mapped_column(String(128))
    agent_type_id: Mapped[str] = mapped_column(String(128), nullable=False)
    version_id: Mapped[str | None] = mapped_column(String(128))
    agent_instance_id: Mapped[str | None] = mapped_column(String(128))
    user_id: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    input: Mapped[dict | None] = mapped_column(JSON)
    output: Mapped[dict | None] = mapped_column(JSON)
    tokens_in: Mapped[int | None] = mapped_column(Integer)
    tokens_out: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Numeric(12, 6))
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)
    ended_at: Mapped[datetime | None] = _timestamptz("ended_at", nullable=True)


class AgentRuntimeConfig(Base):
    """Configuración de runtime cacheada en el AI Service para un tipo de agente.
    Refleja la versión activa del backend (sincronizada vía endpoint interno)."""

    __tablename__ = "agent_runtime_configs"
    __table_args__ = (
        UniqueConstraint("agent_type_id", name="uq_agent_runtime_configs_agent_type_id"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    agent_type_id: Mapped[str] = mapped_column(String(36), nullable=False)
    version_id: Mapped[str | None] = mapped_column(String(36))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    config: Mapped[dict] = mapped_column(JSON, nullable=False)
    synced_at: Mapped[datetime | None] = _timestamptz("synced_at", nullable=True)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)
    updated_at: Mapped[datetime | None] = _timestamptz("updated_at", nullable=True)


# --- Event log append-only de Vita (tarea 2.4) ---------------------------------
# Una fila por turno + eventos ordenados (nodo, tool, LLM, política). Solo
# metadata técnica: nunca texto del paciente, respuestas ni resultados de tools.
# Un trigger de BD rechaza UPDATE (append-only); DELETE queda para retención.
VITA_CHANNELS = ("text", "voice", "whatsapp")
VITA_TURN_STATUSES = ("completed", "failed", "cancelled", "rejected")
VITA_EVENT_KINDS = ("node", "tool", "llm", "policy")


class VitaTurn(Base):
    """Turno de Vita en cualquier canal (sin contenido clínico duplicado)."""

    __tablename__ = "vita_turns"
    __table_args__ = (
        CheckConstraint(f"channel IN {VITA_CHANNELS}", name="ck_vita_turns_channel"),
        CheckConstraint(f"status IN {VITA_TURN_STATUSES}", name="ck_vita_turns_status"),
        CheckConstraint("finished_at >= started_at", name="ck_vita_turns_time_order"),
        Index("ix_vita_turns_thread_started", "thread_id", "started_at"),
        Index("ix_vita_turns_patient_started", "patient_id", "started_at"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False)
    patient_id: Mapped[str | None] = mapped_column(String(128))
    channel: Mapped[str] = mapped_column(String(16), nullable=False)
    agent_id: Mapped[str | None] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    started_at: Mapped[datetime] = _timestamptz("started_at")
    finished_at: Mapped[datetime] = _timestamptz("finished_at")
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    tokens_in: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    tokens_out: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    cost_usd: Mapped[float | None] = mapped_column(Numeric(12, 6))
    error_code: Mapped[str | None] = mapped_column(String(64))
    # Referencias (no copias): ejecución de observabilidad y mensaje del hilo.
    execution_id: Mapped[str | None] = mapped_column(String(64))
    message_ref: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)


class VitaTurnEvent(Base):
    """Evento ordenado dentro de un turno (nodo, tool, LLM o decisión de política)."""

    __tablename__ = "vita_turn_events"
    __table_args__ = (
        UniqueConstraint("turn_id", "seq", name="uq_vita_turn_events_turn_seq"),
        CheckConstraint(f"kind IN {VITA_EVENT_KINDS}", name="ck_vita_turn_events_kind"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    turn_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey(f"{SCHEMA}.vita_turns.id", ondelete="CASCADE"),
        nullable=False,
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    tokens_in: Mapped[int | None] = mapped_column(Integer)
    tokens_out: Mapped[int | None] = mapped_column(Integer)
    error_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)


class VitaVoiceEvent(Base):
    """Etapa técnica de un turno de voz emitida por la IA, la API o el teléfono.

    Va aparte de `vita_turn_events` porque llega después del cierre del turno o sin
    que exista. Sin paciente, usuario ni hilo. Caduca a los 90 días.
    """

    __tablename__ = "vita_voice_events"
    __table_args__ = (
        CheckConstraint("source IN ('ai', 'api', 'app')", name="ck_vita_voice_events_source"),
        CheckConstraint("elapsed_ms >= 0", name="ck_vita_voice_events_elapsed"),
        CheckConstraint("amount > 0", name="ck_vita_voice_events_amount"),
        Index("ix_vita_voice_events_session_recorded", "session_id", "recorded_at"),
        Index("ix_vita_voice_events_recorded", "recorded_at"),
        Index(
            "uq_vita_voice_events_natural",
            "session_id",
            "source",
            "stage",
            "seq",
            "code",
            text("COALESCE(reason, '')"),
            text("COALESCE(ordinal, -1 - provider_turn, 0)"),
            unique=True,
        ),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = mapped_column(Uuid(as_uuid=False), primary_key=True)
    session_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey(f"{SCHEMA}.vita_voice_sessions.id", ondelete="CASCADE")
    )
    ordinal: Mapped[int | None] = mapped_column(Integer)
    provider_turn: Mapped[int | None] = mapped_column(Integer)
    source: Mapped[str] = mapped_column(String(8), nullable=False)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    code: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(64))
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    elapsed_ms: Mapped[int | None] = mapped_column(Integer)
    screen: Mapped[str | None] = mapped_column(String(64))
    tool: Mapped[str | None] = mapped_column(String(64))
    # Cuántos eventos se perdieron; solo en la etapa `capture`.
    amount: Mapped[int | None] = mapped_column(Integer)
    language: Mapped[str | None] = mapped_column(String(2))
    release: Mapped[str | None] = mapped_column(String(40))
    qa: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    recorded_at: Mapped[datetime] = _timestamptz("recorded_at", default_now=True)


VITA_ATTACHMENT_KINDS = ("image", "pdf")


class VitaAttachment(Base):
    """Adjunto efímero del chat Vita (Ola B, D6).

    Guarda solo el binario validado y metadatos mínimos durante el TTL. No guarda
    el nombre original del archivo ni texto extraído: el texto vive únicamente en
    el turno que lo usa. No forma parte del expediente ni del RAG privado.
    """

    __tablename__ = "vita_attachments"
    __table_args__ = (
        CheckConstraint(f"kind IN {VITA_ATTACHMENT_KINDS}", name="ck_vita_attachments_kind"),
        CheckConstraint("size_bytes > 0", name="ck_vita_attachments_size"),
        CheckConstraint("expires_at > created_at", name="ck_vita_attachments_ttl"),
        Index("ix_vita_attachments_patient", "patient_id", "expires_at"),
        Index("ix_vita_attachments_expires_at", "expires_at"),
        {"schema": SCHEMA},
    )

    id: Mapped[str] = _uuid()
    patient_id: Mapped[str] = mapped_column(Uuid(as_uuid=False), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False)
    # thread_id del cliente (sin prefijo de usuario); opcional si aún no hay hilo.
    thread_id: Mapped[str | None] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(8), nullable=False)
    content_type: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    content: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    created_at: Mapped[datetime] = _timestamptz("created_at", default_now=True)
    expires_at: Mapped[datetime] = _timestamptz("expires_at")
