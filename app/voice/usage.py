"""Límite mensual de minutos de voz por paciente (control de costo).

El minuto de voz es el costo más alto por usuario. Antes de emitir una sesión se suma lo
usado en el mes calendario (UTC) y, si ya se agotó, la sesión nueva se rechaza con 429
`voice_quota_exceeded`. No cambia la conversación ni el agente: sólo decide si abre una nueva.

- Apagado por defecto (`vita_voice_monthly_limit_seconds = 0`): sin límite, sin llamadas extra.
- La duración real sale de ElevenLabs (`call_duration_secs`) y se concilia de forma perezosa,
  una vez que la llamada ya terminó. Mientras tanto, una sesión reciente cuenta el tiempo
  transcurrido desde que se emitió, con el tope de una llamada, para que abrir sesiones en
  ráfaga no evada el límite.
- Es control de costo, no de seguridad: ante un fallo propio (base de datos, proveedor) NO
  se bloquea al paciente. Sólo se registran códigos, nunca frases ni identificadores.
"""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update

from app.core.config import Settings
from app.db.engine import async_session
from app.voice.client import get_call_duration
from app.voice.store import VitaVoiceSession, VoiceContextError

logger = logging.getLogger(__name__)

# Una llamada del agente no supera el TTL de sesión (600 s).
CALL_CAP_SECONDS = 600
# Pasado este tiempo la llamada ya terminó y su duración es definitiva en el proveedor.
RECONCILE_AFTER = timedelta(minutes=30)
# Menos que esto no alcanza para una conversación útil.
MIN_USEFUL_SECONDS = 30
# Conciliar es una llamada HTTP por sesión: se acota por petición.
MAX_RECONCILE_PER_CHECK = 10


@dataclass(frozen=True)
class UsageRow:
    id: str
    conversation_id: str
    created_at: datetime
    duration_seconds: int | None


def month_start(now: datetime) -> datetime:
    now = now.astimezone(UTC)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def used_seconds(rows: list[UsageRow], now: datetime) -> int:
    """Duración conciliada, o el tiempo transcurrido (con tope) si aún no se concilió."""
    total = 0
    for row in rows:
        if row.duration_seconds is not None:
            total += max(row.duration_seconds, 0)
        else:
            elapsed = int((now - row.created_at).total_seconds())
            total += min(max(elapsed, 0), CALL_CAP_SECONDS)
    return total


def remaining_seconds(limit: int, used: int) -> int:
    return max(limit - used, 0)


async def _month_rows(user_id: str, since: datetime) -> list[UsageRow]:
    async with async_session() as session:
        result = await session.execute(
            select(
                VitaVoiceSession.id,
                VitaVoiceSession.conversation_id,
                VitaVoiceSession.created_at,
                VitaVoiceSession.duration_seconds,
            ).where(VitaVoiceSession.user_id == user_id, VitaVoiceSession.created_at >= since)
        )
        return [UsageRow(*row) for row in result.all()]


async def _reconcile(settings: Settings, rows: list[UsageRow], now: datetime) -> list[UsageRow]:
    """Guarda la duración real de las llamadas ya terminadas y devuelve las filas al día."""
    pending = [
        r for r in rows if r.duration_seconds is None and now - r.created_at >= RECONCILE_AFTER
    ][:MAX_RECONCILE_PER_CHECK]
    if not pending:
        return rows
    known: dict[str, int] = {}
    for row in pending:
        seconds = await get_call_duration(settings, row.conversation_id)
        if seconds is not None:
            known[row.id] = min(seconds, CALL_CAP_SECONDS * 6)
    if known:
        async with async_session() as session:
            for session_id, seconds in known.items():
                await session.execute(
                    update(VitaVoiceSession)
                    .where(
                        VitaVoiceSession.id == session_id,
                        VitaVoiceSession.duration_seconds.is_(None),
                    )
                    .values(duration_seconds=seconds)
                )
            await session.commit()
    return [
        UsageRow(r.id, r.conversation_id, r.created_at, known.get(r.id, r.duration_seconds))
        for r in rows
    ]


async def check_voice_quota(settings: Settings, user_id: str) -> int | None:
    """Segundos que le quedan al paciente este mes; None si no hay límite o no se pudo medir.

    Lanza `VoiceContextError("voice_quota_exceeded", 429)` si ya no le alcanza para una llamada.
    """
    limit = settings.vita_voice_monthly_limit_seconds
    if limit <= 0:
        return None
    now = datetime.now(UTC)
    try:
        rows = await _month_rows(user_id, month_start(now))
        rows = await _reconcile(settings, rows, now)
        left = remaining_seconds(limit, used_seconds(rows, now))
    except Exception as exc:  # control de costo: nunca bloquear por un fallo propio
        logger.warning("Voice quota: no se pudo medir el uso (%s)", type(exc).__name__)
        return None
    if left < MIN_USEFUL_SECONDS:
        logger.info("Voice quota: límite mensual agotado")
        raise VoiceContextError("voice_quota_exceeded", 429, metadata={"remaining_seconds": 0})
    return left
