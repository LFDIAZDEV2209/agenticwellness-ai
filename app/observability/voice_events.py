"""Eventos técnicos de Vita por voz, unidos por sesión y ordinal del turno.

Todo valor sale de una lista cerrada o de un patrón sin espacio para una frase.
Lo que no encaja se descarta entero y sin copiarlo a los logs. Nunca se guarda
paciente, usuario ni hilo. Contrato: `docs/vita-voice-events.md`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

from anyio import fail_after
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic.alias_generators import to_camel
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import VitaVoiceEvent
from app.voice.context import verify_context
from app.voice.store import VitaVoiceSession, VitaVoiceTurn, VoiceContextError

logger = logging.getLogger(__name__)

MAX_EVENTS_PER_BATCH = 50
MAX_EVENTS_PER_SESSION = 500
RETENTION = timedelta(days=90)
_WRITE_TIMEOUT_SECONDS = 1
_PURGE_INTERVAL_SECONDS = 3600
# Margen para lo que se informa justo al terminar: cierre, corte y fin del proxy.
_LATE = timedelta(minutes=5)
_AFTER_CLOSE = frozenset({"session_close", "connection"})
_WITHOUT_TURN = frozenset({"session_open", "session_close", "connection", "capture"})
# Únicas etapas útiles cuando el contexto no identifica una sesión.
_WITHOUT_SESSION = frozenset({"proxy", "admission", "capture"})

UNKNOWN_REASON = "unknown"
STAGES: dict[str, dict[str, list[str]]] = json.loads(
    Path(__file__).with_name("voice-events.json").read_text(encoding="utf-8")
)["stages"]
_PILOT = json.loads(
    (Path(__file__).parents[1] / "vita" / "pilot-catalog.json").read_text(encoding="utf-8")
)["catalog"]
SCREENS = frozenset(_PILOT["navigate"])
TOOLS = frozenset(_PILOT) | frozenset(_PILOT["capture"])


class VoiceSessionNotFoundError(Exception):
    """Sesión inexistente, ajena o vencida: el llamador no distingue el motivo."""


class _Wire(BaseModel):
    model_config = ConfigDict(
        extra="forbid", alias_generator=to_camel, populate_by_name=True, hide_input_in_errors=True
    )


class VoiceEventIn(_Wire):
    """Un evento. `id` lo pone quien emite para que repetir el envío no duplique."""

    id: UUID
    stage: str
    code: str
    # Fase del corte o código del rechazo, solo en las etapas que declaran `reasons`.
    reason: str | None = None
    # Repetición de la misma etapa en el turno: 0, 1, 2… La fija quien emite.
    seq: int = Field(strict=True, ge=0, le=1_000_000)
    elapsed_ms: Annotated[int, Field(strict=True, ge=0, le=3_600_000)] | None = None
    screen: str | None = None
    tool: str | None = None
    # Eventos perdidos por quien emite. Obligatorio en `capture` y solo ahí.
    amount: Annotated[int, Field(strict=True, ge=1, le=1_000_000)] | None = None

    @model_validator(mode="after")
    def in_catalog(self):
        stage = STAGES.get(self.stage)
        if stage is None or self.code not in (*stage["ok"], *stage["fail"]):
            raise ValueError("unknown_stage_or_code")
        if (self.stage == "capture") != (self.amount is not None):
            raise ValueError("amount_only_for_capture")
        if self.screen is not None and self.screen not in SCREENS:
            raise ValueError("unknown_screen")
        if self.tool is not None and self.tool not in TOOLS:
            raise ValueError("unknown_tool")
        if self.reason is not None and self.reason not in stage.get("reasons", ()):
            # Un motivo aún sin catalogar no debe ocultar el fallo. El valor no se guarda.
            self.reason = UNKNOWN_REASON
        return self


class VoiceEventBatch(_Wire):
    """Lote de una sola sesión.

    La API identifica la sesión con el contexto firmado que recibió del proveedor
    o con `sessionId`. Los eventos del teléfono exigen además el titular que la API
    obtuvo del JWT.
    """

    source: Literal["api", "app"]
    session_token: str | None = Field(default=None, min_length=1, max_length=4096)
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,36}$")
    user_id: UUID | None = None
    provider_turn: int | None = Field(default=None, ge=0, le=1_000_000)
    ordinal: int | None = Field(default=None, ge=1, le=1_000_000)
    # Commit o versión numérica: un texto libre no cabe en este patrón.
    release: str | None = Field(
        default=None, pattern=r"^(?:[0-9a-f]{7,40}|\d{1,4}(?:\.\d{1,6}){1,3}(?:\+\d{1,8})?)$"
    )
    # Se validan uno a uno: un evento inválido no arrastra al resto.
    events: list[object]

    @model_validator(mode="after")
    def one_session_reference(self):
        if (self.session_token is None) == (self.session_id is None):
            raise ValueError("one_session_reference_required")
        if self.session_id is not None and self.user_id is None:
            raise ValueError("owner_required")
        if self.source == "app" and (
            self.session_id is None or self.provider_turn is not None or self.ordinal is not None
        ):
            raise ValueError("app_cannot_set_turn")
        return self


class AiVoiceEventBatch(VoiceEventBatch):
    """Lote de la propia IA. No entra por HTTP: ya resolvió la sesión por su cuenta."""

    source: Literal["ai"] = "ai"

    @model_validator(mode="after")
    def one_session_reference(self):
        if (self.session_token is None) == (self.session_id is None):
            raise ValueError("one_session_reference_required")
        return self


def accepted_events(batch: VoiceEventBatch) -> list[VoiceEventIn]:
    """Eventos del catálogo que este origen puede emitir. El resto se descarta."""
    result = []
    for raw in batch.events[:MAX_EVENTS_PER_BATCH]:
        try:
            event = VoiceEventIn.model_validate(raw)
        except ValidationError:
            continue
        if batch.source in STAGES[event.stage]["sources"]:
            result.append(event)
    return result


def is_qa(user_id: str) -> bool:
    accounts = get_settings().vita_qa_user_ids.split(",")
    return user_id.lower() in {account.strip().lower() for account in accounts if account.strip()}


def _token_session(token: str) -> str | None:
    """Sesión del contexto firmado, con margen para un turno que acaba al vencer."""
    secret = get_settings().vita_voice_context_secret
    for now in (None, int(time.time() - _LATE.total_seconds())):
        try:
            return verify_context(token, secret, now=now)[0]
        except VoiceContextError:
            continue
    return None


async def _session_for(
    db: AsyncSession, batch: VoiceEventBatch, events: list[VoiceEventIn]
) -> tuple[VitaVoiceSession | None, list[VoiceEventIn]]:
    if batch.session_token is not None:
        session_id = _token_session(batch.session_token)
        record = await db.get(VitaVoiceSession, session_id) if session_id else None
        return record, events if record else [e for e in events if e.stage in _WITHOUT_SESSION]
    record = await db.get(VitaVoiceSession, batch.session_id)
    if batch.source == "ai":
        # También cuando está cerrada: ese puede ser el motivo del rechazo.
        return record, events if record else [e for e in events if e.stage in _WITHOUT_SESSION]
    now = datetime.now(UTC)
    if (
        record is None
        or record.user_id.lower() != str(batch.user_id)
        or record.expires_at + _LATE <= now
    ):
        raise VoiceSessionNotFoundError
    if record.revoked or record.expires_at <= now:
        events = [e for e in events if e.stage in _AFTER_CLOSE]
    return record, events


async def _ordinal_for(db: AsyncSession, batch: VoiceEventBatch, session_id: str) -> int | None:
    """Ordinal explícito, el del contador del proveedor o el último admitido.

    La IA conoce el suyo: si no lo da, el turno no llegó a admitirse.
    """
    if batch.ordinal is not None or batch.source == "ai":
        return batch.ordinal
    query = select(func.max(VitaVoiceTurn.ordinal)).where(VitaVoiceTurn.session_id == session_id)
    if batch.provider_turn is not None:
        query = query.where(VitaVoiceTurn.provider_turn == batch.provider_turn)
    return await db.scalar(query)


def _turnless(event: VoiceEventIn) -> bool:
    # Un rechazo no creó turno y el contador del proveedor se repite: inferirlo
    # colgaría el fallo del turno anterior. Se conserva solo el contador.
    return event.stage in _WITHOUT_TURN or event.code == "upstream_rejected"


async def ingest(db: AsyncSession, batch: VoiceEventBatch) -> int:
    """Guarda los eventos válidos y devuelve cuántos son nuevos."""
    events = accepted_events(batch)
    if not events:
        return 0
    with fail_after(_WRITE_TIMEOUT_SECONDS):
        record, events = await _session_for(db, batch, events)
        ordinal = None
        if record is not None:
            stored = await db.scalar(
                select(func.count())
                .select_from(VitaVoiceEvent)
                .where(VitaVoiceEvent.session_id == record.id)
            )
            events = events[: max(0, MAX_EVENTS_PER_SESSION - (stored or 0))]
            ordinal = await _ordinal_for(db, batch, record.id)
        if not events:
            return 0
        rows = [
            {
                "id": str(event.id),
                "session_id": record.id if record else None,
                "ordinal": None if _turnless(event) else ordinal,
                "provider_turn": batch.provider_turn,
                "source": batch.source,
                "stage": event.stage,
                "code": event.code,
                "reason": event.reason,
                "seq": event.seq,
                "elapsed_ms": event.elapsed_ms,
                "screen": event.screen,
                "tool": event.tool,
                "amount": event.amount,
                "language": record.language if record else None,
                "release": batch.release,
                "qa": is_qa(record.user_id) if record else False,
            }
            for event in events
        ]
        saved = await db.scalars(
            insert(VitaVoiceEvent).on_conflict_do_nothing().returning(VitaVoiceEvent.id), rows
        )
        count = len(saved.all())
        await db.commit()
    return count


async def record_ai_events(
    batch: dict[str, Any], *, session_factory: Callable[[], Any] | None = None
) -> bool:
    """Registro de la propia IA. Nunca lanza ni copia valores al log. `False`: se perdió."""
    try:
        if not get_settings().vita_observability_enabled:
            return True
        if session_factory is None:
            from app.db.engine import async_session as session_factory
        async with session_factory() as db:
            await ingest(db, AiVoiceEventBatch.model_validate(batch))
        return True
    except Exception as exc:
        logger.warning("vita_voice_events_failed error=%s", type(exc).__name__)
        return False


async def purge_expired(db: AsyncSession, *, now: datetime | None = None) -> int:
    limit = (now or datetime.now(UTC)) - RETENTION
    result = await db.execute(delete(VitaVoiceEvent).where(VitaVoiceEvent.recorded_at <= limit))
    await db.commit()
    return result.rowcount or 0


@asynccontextmanager
async def voice_events_purge_worker():
    """Purga periódica, idempotente entre instancias. Corre aunque la ingesta esté apagada."""
    from app.db.engine import async_session

    async def run() -> None:
        while True:
            try:
                async with asyncio.timeout(30), async_session() as session:
                    purged = await purge_expired(session)
                if purged:
                    logger.info("vita_voice_events_purged count=%d", purged)
            except Exception as exc:
                logger.error("vita_voice_events_purge_failed error=%s", type(exc).__name__)
            await asyncio.sleep(_PURGE_INTERVAL_SECONDS)

    task = asyncio.create_task(run(), name="vita-voice-events-purge")
    try:
        yield
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
