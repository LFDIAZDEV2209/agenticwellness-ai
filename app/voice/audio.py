"""Copia opcional de audio tras verificar la conversación. Nunca habilita la grabación."""

import asyncio
import logging
import os
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

import httpx

from app.core.config import get_settings
from app.voice import evidence
from app.voice.store import VitaVoiceSession

logger = logging.getLogger(__name__)
MAX_AUDIO = 16 * 1024 * 1024


async def archive_verified_audio(record: VitaVoiceSession) -> None:
    """Solo para sesiones cerradas, verificadas y posteriores a la autorización del entorno."""
    since = os.getenv("VITA_AUDIO_ARCHIVE_FROM")
    if not since:
        return
    try:
        settings = get_settings()
        now = datetime.now(UTC)
        if (
            settings.provider_privacy_block_external_voice
            or not settings.elevenlabs_api_key
            or record.runtime_mode != "vita"
            or not record.version_id
            or record.version_id != settings.vita_elevenlabs_version_id
            or record.agent_id != settings.vita_elevenlabs_agent_id
            or (not record.revoked
            and record.expires_at > now)
            or not datetime.fromisoformat(since) <= record.created_at <= now
            or record.created_at + timedelta(days=30) <= now
        ):
            return
        key = settings.vita_voice_context_secret
        url = (
            f"{settings.elevenlabs_base_url.rstrip('/')}/v1/convai/conversations/"
            f"{quote(record.conversation_id, safe='')}/audio"
        )
        body = bytearray()
        async with asyncio.timeout(4), httpx.AsyncClient(follow_redirects=False) as client:
            async with client.stream(
                "GET", url, headers={"xi-api-key": settings.elevenlabs_api_key}
            ) as response:
                response.raise_for_status()
                if not response.headers.get("content-type", "").lower().startswith("audio/"):
                    raise ValueError("audio_content")
                async for chunk in response.aiter_bytes(65536):
                    if len(body) + len(chunk) > MAX_AUDIO:
                        raise ValueError("audio_limit")
                    body.extend(chunk)
            if not body:
                raise ValueError("audio_empty")
            await evidence.store(
                key,
                "audio",
                evidence.digest(key, "audio", record.id),
                bytes(body),
                False,
                record.created_at,
            )
    except Exception as exc:
        logger.warning("vita_audio_archive_failed type=%s", type(exc).__name__)
