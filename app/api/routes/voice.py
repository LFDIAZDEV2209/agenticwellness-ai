"""Endpoint interno de sesiones de voz (backend .NET → AI Service).

Autenticación: X-Internal-Key (mismo patrón que /internal/agents). El backend
valida el JWT del paciente, audita y luego llama aquí; este endpoint emite el
signed URL y devuelve identificadores seguros. Nunca se registra el signed
URL ni la API key en logs.
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from app.api.provider_privacy import require_private_voice
from app.api.security import require_internal_key
from app.core.config import get_settings
from app.voice.client import VoiceSessionError, create_signed_url, verify_patient_voice_version
from app.voice.schemas import VoiceSessionRequest, VoiceSessionResponse
from app.voice.store import VoiceContextError, voice_store
from app.voice.usage import check_voice_quota


def _normalize_voice_language(language: str | None) -> str | None:
    """Normaliza el idioma de la app: solo 'en'/'es' son válidos; resto ⇒ None."""
    normalized = (language or "").strip().lower()
    return normalized if normalized in ("en", "es") else None


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/internal",
    tags=["internal"],
    dependencies=[Depends(require_internal_key)],
)


@router.post(
    "/voice/session",
    response_model=VoiceSessionResponse,
    response_model_exclude_none=True,
    dependencies=[Depends(require_private_voice)],
)
async def create_voice_session(payload: VoiceSessionRequest) -> VoiceSessionResponse:
    """Emite una sesión temporal de voz para un paciente autenticado.

    El backend valida identidad/estado/rate limit/auditoría ANTES de llamar
    aquí; este endpoint solo materializa la sesión contra ElevenLabs.
    """
    settings = get_settings()

    if not settings.voice_enabled:
        logger.warning("Voice session solicitada con VOICE_ENABLED=false")
        raise HTTPException(status_code=503, detail="Voz deshabilitada en este entorno.")
    if (
        payload.supports_vita_voice
        and settings.vita_runtime_enabled
        and not settings.vita_voice_enabled
    ):
        # Vita no debe degradarse a audio directo del proveedor, que omite el validador.
        raise HTTPException(status_code=503, detail="vita_voice_safety_unavailable")
    remaining = None
    if payload.supports_vita_voice:
        # Antes de gastar una conversación del proveedor: el minuto de voz es el costo mayor.
        try:
            remaining = await check_voice_quota(settings, payload.user_id)
        except VoiceContextError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    if settings.vita_voice_enabled and payload.supports_vita_voice:
        from app.vita.client import VitaAccessError
        from app.voice.vita_session import create_vita_session

        try:
            created = await create_vita_session(payload)
            return created.model_copy(update={"remaining_seconds": remaining})
        except VoiceContextError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        except VitaAccessError as exc:
            raise HTTPException(status_code=403, detail="vita_access_unavailable") from exc
        except VoiceSessionError as exc:
            raise HTTPException(status_code=exc.status or 502, detail=exc.safe_message) from exc
    if not settings.elevenlabs_api_key or not settings.elevenlabs_agent_id:
        logger.error("Voice session: configuración ElevenLabs incompleta")
        raise HTTPException(
            status_code=503,
            detail="Configuración de voz incompleta (ELEVENLABS_API_KEY / ELEVENLABS_AGENT_ID).",
        )

    # Cada idioma apunta a una instantánea aprobada. No se modifica el agente
    # global ni se recurre a su configuración mutable si falta la instantánea.
    language = _normalize_voice_language(payload.language) or "es"
    version_id = (
        settings.elevenlabs_patient_version_en
        if language == "en"
        else settings.elevenlabs_patient_version_es
    )
    if settings.voice_review_verification_enabled and (
        not version_id or not version_id.startswith("agtvrsn_")
    ):
        raise HTTPException(status_code=503, detail="La voz no está disponible en este momento.")
    try:
        if settings.voice_review_verification_enabled:
            await verify_patient_voice_version(
                settings, settings.elevenlabs_agent_id, version_id, language
            )
        else:
            version_id = None
        session = await create_signed_url(settings, settings.elevenlabs_agent_id, version_id)
    except VoiceSessionError as exc:
        # Mapeo a HTTP: el detalle interno quedó logueado en el cliente.
        status = exc.status or 502
        logger.error("Voice session fallo status=%s", status)
        raise HTTPException(status_code=status, detail=exc.safe_message) from exc

    logger.info("Voice session creada")

    extra = {}
    if payload.supports_vita_voice:
        from app.voice.vita_session import reserve_binding

        try:
            record = await reserve_binding(
                payload,
                session,
                agent_id=settings.elevenlabs_agent_id,
                version_id=version_id,
                runtime_mode="legacy",
            )
        except VoiceContextError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        extra = {
            "thread_id": record.thread_id,
            "session_id": record.id,
            "expires_at": record.expires_at,
            "runtime_mode": "legacy",
        }
    return VoiceSessionResponse(
        signed_url=session["signed_url"],
        agent_id=settings.elevenlabs_agent_id,
        conversation_id=session["conversation_id"],
        remaining_seconds=remaining,
        **extra,
    )


@router.delete("/voice/session/{session_id}", status_code=204)
async def revoke_voice_session(session_id: str, user_id: str = Query(min_length=1)) -> Response:
    try:
        await voice_store.revoke(session_id, user_id)
    except VoiceContextError as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return Response(status_code=204)
