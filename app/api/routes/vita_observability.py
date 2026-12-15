"""Ingesta interna de eventos técnicos de Vita por voz (backend → AI, `X-Internal-Key`)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import BaseModel, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_db_session
from app.api.security import require_internal_key
from app.core.config import get_settings
from app.observability.voice_events import VoiceEventBatch, VoiceSessionNotFoundError, ingest

logger = logging.getLogger(__name__)


def require_observability() -> None:
    if not get_settings().vita_observability_enabled:
        raise HTTPException(status_code=404, detail="vita_observability_disabled")


router = APIRouter(
    prefix="/internal/vita/observability",
    tags=["vita-observability"],
    dependencies=[Depends(require_internal_key), Depends(require_observability)],
)


class IngestResponse(BaseModel):
    accepted: int
    discarded: int


@router.post("/events", status_code=202)
async def ingest_events(
    payload: dict = Body(...), session: AsyncSession = Depends(get_db_session)
) -> IngestResponse:
    """`discarded` incluye lo que está fuera del catálogo, repetido o sobre el tope."""
    try:
        batch = VoiceEventBatch.model_validate(payload)
    except ValidationError:
        # Sin el detalle de pydantic: repetiría los valores recibidos.
        raise HTTPException(status_code=422, detail="vita_voice_events_invalid") from None
    try:
        accepted = await ingest(session, batch)
    except VoiceSessionNotFoundError:
        raise HTTPException(status_code=404, detail="voice_session_not_found") from None
    except (SQLAlchemyError, TimeoutError) as exc:
        logger.warning("vita_voice_events_failed error=%s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="vita_voice_events_unavailable") from None
    return IngestResponse(accepted=accepted, discarded=len(batch.events) - accepted)
