"""Custom LLM detrás de BACK: cabeceras ligadas a sesión, SSE sin prompts internos."""

import asyncio
import hashlib
import hmac
import json
import logging
import time
from contextlib import aclosing, suppress
from typing import Literal

from anyio import CancelScope
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from app.api.deps import get_db_session, get_graph
from app.api.message_text import extract_message_text
from app.api.provider_privacy import require_private_voice
from app.api.routes.chat import _build_config, _check_rate_limit, _last_ai_message, _public_actions
from app.api.schemas import ChatRequest
from app.api.streaming import ClosingStreamingResponse as StreamingResponse
from app.core.config import get_settings
from app.history.service import history_service
from app.observability.turn_trace import (
    TurnTraceCollector,
    attach_collector,
    error_code,
    persist_turn,
)
from app.observability.voice_capture import (
    CapturedVoiceRoute,
    step_sent,
    turn_admitted,
    turn_routed,
    ui_return_rejected,
)
from app.safety.vita_delivery import classify_output, fallback_text, fingerprint, safety_reason
from app.vita.capture import bare_confirmation, has_pending_proposals, previous_turn_proposals
from app.vita.client import VitaAccessError, read_catalog
from app.vita.locking import ThreadBusyError
from app.vita.pilot import pilot_context, pilot_exchange, voice_steps
from app.vita.portions import revise_meal
from app.vita.runtime import resolve_turn
from app.voice import client_ui, evidence, supplements
from app.voice.context import verify_context
from app.voice.delivery import VoiceSentenceEmitter, voice_turn_has_results
from app.voice.input import compose_voice_input, pending_voice_order, recent_voice_data
from app.voice.language import (
    conversation_language,
    is_silence,
    language_chunk,
    language_switch,
    latest_user_index,
    valid_language_followup,
)
from app.voice.prefix import VoicePrefix
from app.voice.store import (
    TurnAdmission,
    VitaVoiceSession,
    VoiceBinding,
    VoiceContextError,
    voice_store,
)
from app.voice.turns import AdmittedVoiceGraph, _thread_slot, prepare_admitted_turn

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/internal/voice/v1", tags=["voice-runtime"], route_class=CapturedVoiceRoute
)


def _log_failure(phase: str, exc: Exception) -> None:
    # Solo códigos propios y tipos: una excepción del proveedor puede contener PHI.
    code = str(exc) if isinstance(exc, (VoiceContextError, ThreadBusyError)) else None
    logger.warning(
        "vita_voice_failure phase=%s error_type=%s code=%s", phase, type(exc).__name__, code
    )


MAX_MESSAGE_CHARS = 8000
MAX_HISTORY_CHARS = 64_000


def fit_history(messages: list) -> list:
    """Ajusta el historial del proveedor en lugar de rechazarlo: un 422 cuelga la llamada.

    Las intervenciones del titular nunca cambian: su número y su contenido identifican el turno.
    De Vita solo importa si habló y qué herramienta pidió, así que basta el inicio de su texto; de
    las herramientas, los resultados del turno vigente. Un resultado que no es texto o no cabe se
    vacía, nunca se corta: medio resultado no prueba nada y cuenta como paso interrumpido.
    """
    last = max(
        (
            i for i, m in enumerate(messages)
            if isinstance(m, dict) and m.get("role") == "user"
            and not (isinstance(m.get("content"), str) and is_silence(m["content"]))
        ),
        default=-1,
    )
    fitted = []
    room = MAX_HISTORY_CHARS - MAX_MESSAGE_CHARS * 2
    for index, message in enumerate(messages):
        if isinstance(message, dict) and message.get("role") in ("tool", "assistant"):
            content = message.get("content")
            if isinstance(content, list) and all(
                isinstance(part, dict) and isinstance(part.get("text"), str) for part in content
            ):
                content = "".join(part["text"] for part in content)
            if not isinstance(content, str):
                content = None if content is None else ""
            elif message["role"] == "assistant":
                content = content.strip()[:200]
            elif index < last or len(content) > min(MAX_MESSAGE_CHARS, room):
                content = ""
            else:
                room -= len(content)
            message = {**message, "content": content}
        fitted.append(message)
    return fitted


class ProviderMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | None = Field(default=None, max_length=MAX_MESSAGE_CHARS)
    tool_calls: list[dict] = Field(default_factory=list, max_length=4)
    tool_call_id: str | None = Field(default=None, max_length=200)


class CompletionRequest(BaseModel):
    # Campos OpenAI del proveedor se ignoran: jamás sobreescriben modelo/tools/KB/prompt.
    model_config = ConfigDict(extra="ignore")
    stream: Literal[True]
    # El tamaño lo acota BACK (1 MiB). Este tope solo evita recorridos desmedidos.
    messages: list[ProviderMessage] = Field(min_length=1, max_length=4096)
    tools: list[dict] = Field(default_factory=list, max_length=16)
    # Silencios seguidos al final del historial. Mayor que cero: ahora no habló nadie.
    _silence: int = PrivateAttr(default=0)

    @model_validator(mode="before")
    @classmethod
    def reject_identity(cls, value):
        if isinstance(value, dict) and any(
            key in value
            for key in (
                "user_id",
                "userId",
                "patient_id",
                "patientId",
                "thread_id",
                "threadId",
                "session_token",
                "sessionToken",
                "conversation_id",
                "conversationId",
            )
        ):
            raise ValueError("identity_must_use_signed_session_headers")
        if isinstance(value, dict) and isinstance(value.get("messages"), list):
            return {**value, "messages": fit_history(value["messages"])}
        return value

    @model_validator(mode="after")
    def validate_history(self):
        # Un silencio no es una intervención del titular. Fuera del historial no cambia el
        # ordinal, la firma, el paso pendiente de pantalla ni la pregunta en curso.
        if self.messages[-1].role == "user" and is_silence(self.messages[-1].content):
            for message in reversed(self.messages):
                if message.role == "user":
                    if not is_silence(message.content):
                        break
                    self._silence += 1
            return self
        self.messages = [
            m for m in self.messages if m.role != "user" or not is_silence(m.content)
        ]
        index = latest_user_index(self.messages)
        if index < 0:
            raise ValueError("last_user_message_required")
        if (
            self.messages[-1].role != "user"
            and not valid_language_followup(self.messages)
            and not client_ui.advertised(self.tools)
        ):
            # Con vita_ui declarada se valida dentro del turno: un 422 cuelga la llamada.
            client_ui.chain(self.messages)
        # Lo que ya dijo el titular crece con la llamada y no llega al modelo desde aquí.
        if sum(len(m.content or "") for m in self.messages[index:]) > MAX_HISTORY_CHARS:
            raise ValueError("history_limit")
        return self


def history_identity(messages: list[ProviderMessage]) -> tuple[int, str, str]:
    inputs = [m.content or "" for m in messages if m.role == "user"]

    def digest(values):
        return hashlib.sha256(
            json.dumps(
                values,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

    return len(inputs), digest(inputs), digest(inputs[:-1])


def require_voice_service(authorization: str | None = Header(default=None)) -> None:
    settings = get_settings()
    if (
        not settings.voice_enabled
        or not settings.vita_runtime_enabled
        or not settings.vita_voice_enabled
        or not settings.vita_voice_transport_verified
        or len(settings.vita_voice_service_key.encode()) < 32
    ):
        raise HTTPException(status_code=503, detail="vita_voice_disabled_or_unverified")
    expected = f"Bearer {settings.vita_voice_service_key}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="voice_service_auth_required")


def _retry_text(language: str) -> str:
    return (
        "That got cut off and I couldn't finish it. Could you say it again?"
        if language == "en"
        else "Se cortó y no pude terminarlo. ¿Me lo repites?"
    )


def _recoverable(exc: Exception) -> bool:
    """Fallos pasajeros de una sesión vigente. Una revocación sigue cerrando sin hablar."""
    return isinstance(exc, (TimeoutError, ThreadBusyError)) or (
        getattr(exc, "status", None) == 503 or getattr(exc, "status_code", None) == 503
    )


def _spoken_retry(response_id: str, language: str) -> StreamingResponse:
    """Cierra el turno con voz. El silencio se oye como una llamada caída."""

    async def speak():
        yield _chunk(response_id, _retry_text(language))
        yield _chunk(response_id, done=True)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        speak(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _silent_reply(response_id: str) -> StreamingResponse:
    """Cierra el turno sin hablar. El proveedor repite la petición si no recibe contenido."""

    async def pause():
        yield _chunk(response_id, " ")
        yield _chunk(response_id, done=True)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        pause(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _chunk(response_id: str, content: str | None = None, *, done=False) -> str:
    payload = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "vita",
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content is not None else {},
                "finish_reason": "stop" if done else None,
            }
        ],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post(
    "/chat/completions",
    dependencies=[Depends(require_voice_service), Depends(require_private_voice)],
)
async def completion(
    payload: CompletionRequest,
    http_request: Request,
    x_vita_session: str = Header(min_length=1),
    x_vita_conversation: str = Header(min_length=1, max_length=200),
    x_vita_turn: int = Header(ge=0, le=1000000),
    session=Depends(get_db_session),
    base_graph=Depends(get_graph),
) -> StreamingResponse:
    request_started = time.perf_counter()
    settings = get_settings()
    try:
        session_id, expiry = verify_context(x_vita_session, settings.vita_voice_context_secret)
        record = await voice_store.get(session_id)
        if (
            record.runtime_mode != "vita"
            or record.conversation_id != x_vita_conversation
            or int(record.expires_at.timestamp()) != expiry
        ):
            raise VoiceContextError("voice_context_binding")
        await read_catalog(record.user_id)
        if payload._silence:
            # Antes de admitir: no gasta modelo ni cupo y no toca el turno ni la propuesta vigentes.
            logger.info("vita_voice_silence code=silence streak=%d", payload._silence)
            return _silent_reply(f"voice:{record.id}:silence:{x_vita_turn}")
        _check_rate_limit(http_request, record.user_id)
        ordinal, prefix, previous = history_identity(payload.messages)
        switch = language_switch(payload.messages, payload.tools, record.language)
        planner_screen = None
        ui_history = []
        ui_return = payload.messages[-1].role != "user" and not valid_language_followup(
            payload.messages
        )
        eligible = (
            getattr(settings, "vita_pilot_enabled", False)
            and record.version_id
            and record.version_id == getattr(settings, "vita_elevenlabs_version_id", None)
            and client_ui.advertised(payload.tools)
        )
        ui_binding = (settings.vita_voice_context_secret, record.id, prefix)

        async def reject_return(code: str) -> StreamingResponse:
            # El proveedor reintenta un rechazo y después cuelga. No se ejecuta nada: se pide
            # la orden otra vez.
            detail = ""
            if code in {"invalid_ui_binding", "ui_step_not_pending"}:
                issued = None
                with suppress(Exception):
                    # Solo diagnóstico: un fallo de lectura no puede cambiar la respuesta.
                    issued = await voice_store.issued_step(record.id, ordinal)
                detail = client_ui.binding_mismatch(payload.messages, ui_binding, issued)
            logger.warning(
                "vita_ui_return_invalid code=%s shape=%s %s",
                code, client_ui.chain_shape(payload.messages), detail,
            )
            ui_return_rejected(code, detail, ordinal)
            return _spoken_retry(
                f"voice:{record.id}:{ordinal}:retry",
                conversation_language(payload.messages, record.language),
            )

        if ui_return:
            if not eligible:
                raise HTTPException(status_code=403, detail="vita_ui_unavailable")
            try:
                ui_history = client_ui.chain(payload.messages)
            except ValueError as exc:
                return await reject_return(str(exc))
        if eligible and not switch and (ui_return or payload.messages[-1].role == "user"):
            screen = await pilot_context(record.user_id, record.id, True)
            if screen and not screen.get("ready") and len(ui_history) <= client_ui.MAX_STEPS:
                planner_screen = screen["screen"]
        binding = VoiceBinding(record.id, record.user_id, record.thread_id, record.conversation_id)
        try:
            admission = await voice_store.admit_turn(
                binding,
                ordinal,
                x_vita_turn,
                prefix,
                previous,
                phase="control" if switch or planner_screen else "utterance",
                returning=(
                    client_ui.signature(*ui_binding, [args for args, _ in ui_history])
                    if ui_history else None
                ),
            )
        except VoiceContextError as exc:
            if str(exc) not in {"invalid_ui_binding", "ui_step_not_pending"}:
                raise
            return await reject_return(str(exc))
        if ui_history:
            # El proveedor puede cambiar el identificador: se anota cómo, nunca su valor.
            logger.info(
                "vita_ui_return %s",
                client_ui.returned_id(
                    payload.messages,
                    client_ui.signature(*ui_binding, [args for args, _ in ui_history]),
                ),
            )
        if admission.action == "wait":
            admission = await voice_store.wait_for_turn(
                admission, timeout=settings.vita_turn_timeout
            )
    except VoiceContextError as exc:
        # Solo códigos de control propios: nunca transcript, firma ni identidad.
        logger.warning(
            "vita_voice_rejected code=%s http=%s flags=%s", str(exc), exc.status, exc.metadata
        )
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except VitaAccessError as exc:
        raise HTTPException(status_code=403, detail="voice_access_unavailable") from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail="voice_turn_wait_timeout") from exc

    turn_admitted(admission.action, admission.ordinal)
    revision = None
    reply = {}

    async def deliver(turn: TurnAdmission, args: dict | None = None) -> StreamingResponse:
        done = [step for step, _ in ui_history]
        call = client_ui.tool_chunk(ui_binding, done, args) if args else None
        return await _deliver_turn(
            turn, record, payload, session, base_graph, request_started, switch, ui_history,
            call, args.get("action") if args else None, revision, reply.get("text"),
            clarification=reply.get("clarification", False),
            capture_order=reply.get("capture_order"), capture=reply.get("capture", False),
            plan=reply.get("plan"),
        )

    if not planner_screen or admission.action != "control":
        return await deliver(admission)

    async def planned_stream():
        nonlocal revision
        confirming = False
        utterance = payload.messages[latest_user_index(payload.messages)].content
        try:
            screen_data = planner_screen
            lang = conversation_language(payload.messages, record.language)
            await voice_store.check_current(admission)
            if not ui_history:
                ack = "One moment. " if lang == "en" else "Un momento. "
                logger.info(
                    "vita_ui_ack elapsed_ms=%d", (time.perf_counter() - request_started) * 1000
                )
                yield _chunk(admission.response_message_id, ack)
                await voice_store.check_current(admission)
                if ordinal > 1:
                    _, cfg = _voice_request(record, payload, admission)
                    await prepare_admitted_turn(
                        voice_store, admission, cfg, base_graph.checkpointer,
                        timeout=settings.vita_turn_timeout,
                    )
                    revision = cfg["configurable"]["vita_history"]
                    async with _thread_slot(
                        voice_store, admission, cfg, timeout=settings.vita_turn_timeout
                    ):
                        await history_service.before_turn_locked(base_graph, cfg)
                        current = await base_graph.aget_state(cfg)
                        messages = (current.values or {}).get("messages", [])
                        confirming = has_pending_proposals(
                            current.values or {}, record.id,
                            cfg["configurable"]["user_message_id"],
                        ) and bare_confirmation(utterance)
                        revised = revise_meal(
                            previous_turn_proposals(messages, len(messages), session=record.id),
                            utterance,
                        )
                        if revised:
                            # Corrige la comida que acaba de oír. Vuelve a proponer, sin guardar.
                            confirming = True
                            code, foods = revised
                            named = [{"name": food["name"]} for food in foods]
                            reply["capture"] = True
                            reply["plan"] = {
                                "steps": [{"type": "capture", "target": "record_meal"}],
                                "capture": True,
                                "only_navigate": False,
                                "direct": {
                                    "name": "record_meal",
                                    "args": {"meal_code": code, "foods": named},
                                },
                            }
                        prior = recent_voice_data(messages, record.id, ordinal)
                        pending = pending_voice_order(messages, record.id, ordinal)
                        await voice_store.check_current(admission)
                    if prior:
                        screen_data = {"screen": planner_screen, "contextDataOnly": prior}
                        if pending:
                            screen_data["pendingOrder"] = pending
            # Un sí o una corrección a la propuesta vigente no es una orden nueva: no hay nada
            # que planificar.
            args = None if confirming else await client_ui.choose(
                utterance, screen_data, ui_history, reply=reply, english=lang == "en",
            )
            if args:
                await voice_store.check_current(admission)
                response = await deliver(admission, args)
            else:
                if supplements.focused_supplements(ui_history):
                    await voice_store.check_current(admission)
                    reply["text"] = await supplements.supplement_reply(record.user_id, lang == "en")
                    await voice_store.check_current(admission)
                response = await deliver(await voice_store.promote_control(admission))
            async with aclosing(response.body_iterator) as stream:
                async for chunk in stream:
                    yield chunk
        except (VoiceContextError, HTTPException, TimeoutError, ThreadBusyError) as exc:
            if str(exc) != "voice_turn_obsolete":
                _log_failure("planner", exc)
                if _recoverable(exc):
                    yield _chunk(
                        admission.response_message_id,
                        _retry_text(conversation_language(payload.messages, record.language)),
                    )
                    yield _chunk(admission.response_message_id, done=True)
                else:
                    yield 'data: {"error":{"code":"voice_turn_interrupted"}}\n\n'
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        planned_stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _voice_request(record: VitaVoiceSession, payload: CompletionRequest, admission: TurnAdmission):
    request = ChatRequest(
        message=compose_voice_input(payload.messages),
        user_id=record.user_id,
        patient_id=record.patient_id,
        thread_id=record.thread_id,
        language=conversation_language(payload.messages, record.language),
    )
    config = _build_config(record.thread_id, request)
    config["configurable"].update(
        {
            "user_message_id": f"voice:{record.id}:{admission.ordinal}:user",
            "assistant_message_id": admission.response_message_id,
            "message_channel": "voice",
            "vita_safety": True,
            "voice_session_id": record.id,
            "voice_user_text": payload.messages[latest_user_index(payload.messages)].content,
        }
    )
    return request, config


async def _deliver_turn(
    admission: TurnAdmission, record: VitaVoiceSession, payload: CompletionRequest,
    session, base_graph, request_started: float, switch: str | None,
    ui_history: list, ui_call: dict | None, action: str | None, revision: dict | None,
    short_reply: str | None,
    *, clarification: bool = False, capture_order: str | None = None, capture: bool = False,
    plan: dict | None = None,
) -> StreamingResponse:
    settings = get_settings()
    ordinal = admission.ordinal
    logger.info("vita_voice_admission action=%s flags=%s", admission.action, admission.metadata)

    def obsolete_response():
        async def finish():
            # Turno antiguo/supersedido: se cierra sin contenido. Los turnos
            # interrumpidos se reintentan como run, no llegan aquí.
            yield _chunk(admission.response_message_id, done=True)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            finish(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    if admission.action == "obsolete":
        return obsolete_response()

    request, config = _voice_request(record, payload, admission)
    collector = (
        TurnTraceCollector(
            request_started=request_started,
            thread_id=config["configurable"]["thread_id"],
            channel="voice",
            patient_id=record.patient_id or record.user_id,
            agent_id=record.agent_id,
        )
        if admission.action == "run"
        else None
    )

    async def trace(status: str, code: str | None = None) -> None:
        if getattr(settings, "environment", "") == "test" or not getattr(
            settings, "database_url", ""
        ):
            return
        with CancelScope(shield=True):
            await evidence.record_turn(
                secret=settings.vita_voice_context_secret, owner=record.user_id, session=record.id,
                ordinal=ordinal, utterance=config["configurable"]["voice_user_text"],
                started=request_started, history=ui_history, status=status, error=code,
                action=action,
                events=collector.events if collector else (),
                intent="language" if switch else None,
            )

    async def record_interruption(status: str, code: str) -> None:
        await trace(status, code)
        if collector is not None:
            with CancelScope(shield=True):
                try:
                    with suppress(VoiceContextError):
                        await voice_store.finish_admission(admission, "interrupted")
                finally:
                    await persist_turn(collector.finish(status=status, error_code=code))

    try:
        if revision is not None:
            config["configurable"]["vita_history"] = revision
        else:
            await prepare_admitted_turn(
                voice_store, admission, config, base_graph.checkpointer,
                timeout=settings.vita_turn_timeout,
            )
    except asyncio.CancelledError:
        await record_interruption("cancelled", "cancelled")
        raise
    except (VoiceContextError, ThreadBusyError) as exc:
        await record_interruption("rejected", error_code(exc))
        if str(exc) == "voice_turn_obsolete":
            return obsolete_response()
        raise HTTPException(status_code=getattr(exc, "status", 409), detail=str(exc)) from exc
    except Exception as exc:
        await record_interruption("failed", error_code(exc))
        raise HTTPException(status_code=503, detail="history_state_unavailable") from exc

    if admission.action == "control":

        async def switch_language():
            outcome = "interrupted"
            response_id = admission.response_message_id
            data = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "vita",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [ui_call or language_chunk(response_id, switch)]},
                        "finish_reason": None,
                    }
                ],
            }
            try:
                async with _thread_slot(
                    voice_store, admission, config, timeout=settings.vita_turn_timeout
                ):
                    await history_service.before_turn_locked(base_graph, config)
                    if ui_call:
                        await voice_store.expect_step(admission, ui_call["id"])
                    else:
                        await voice_store.check_current(admission)
                    if ui_call:
                        logger.info(
                            "vita_ui_step index=%d elapsed_ms=%d",
                            len(ui_history), (time.perf_counter() - request_started) * 1000,
                        )
                        step_sent(action)
                    yield f"data: {json.dumps(data)}\n\n"
                    data["choices"] = [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
                    yield f"data: {json.dumps(data)}\n\n"
                    outcome = "requested"
                    yield "data: [DONE]\n\n"
            except (VoiceContextError, ThreadBusyError) as exc:
                if str(exc) == "voice_turn_obsolete":
                    yield _chunk(response_id, done=True)
                    yield "data: [DONE]\n\n"
                else:
                    _log_failure("language", exc)
                    yield 'data: {"error":{"code":"voice_turn_interrupted"}}\n\n'
            finally:
                await trace(outcome, None if outcome == "requested" else "tool_interrupted")

        return StreamingResponse(
            switch_language(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    if admission.action == "replay":

        async def replay():
            try:
                async with _thread_slot(
                    voice_store, admission, config, timeout=settings.vita_turn_timeout
                ):
                    await history_service.before_turn_locked(base_graph, config)
                    await voice_store.check_current(admission, completed_ok=True)
                    current = await base_graph.aget_state(config)
                    messages = (current.values or {}).get("messages", [])
                    replay_index = next(
                        (
                            i
                            for i, m in enumerate(messages)
                            if m.id == admission.response_message_id
                        ),
                        None,
                    )
                    if replay_index is None:
                        raise VoiceContextError("voice_receipt_without_checkpoint", 409)
                    replay_message = messages[replay_index]
                    saved = extract_message_text(replay_message.content)
                    stored_reason = safety_reason(replay_message)
                    reason = stored_reason or classify_output(saved, turn=messages[:replay_index])
                    if reason and not stored_reason:
                        audit = TurnTraceCollector(
                            thread_id=config["configurable"]["thread_id"],
                            channel="voice",
                            patient_id=record.patient_id or record.user_id,
                            agent_id=record.agent_id,
                        )
                        audit.record_safety_block(fingerprint(saved), reason)
                        await persist_turn(
                            audit.finish(
                                status="rejected",
                                error_code=reason,
                                message_ref=admission.response_message_id,
                            )
                        )
                        await voice_store.check_current(admission, completed_ok=True)
                    text = VoiceSentenceEmitter(request.language).finish(
                        # La pregunta guardada ante una salida incompleta es texto propio.
                        fallback_text(reason, request.language)
                        if reason and not (stored_reason == "empty_answer" and saved.strip())
                        else saved,
                        has_results=voice_turn_has_results(current.values or {}),
                        allow_standalone=True,
                    )
                    if text:
                        yield _chunk(admission.response_message_id, text)
                    yield _chunk(admission.response_message_id, done=True)
                    yield "data: [DONE]\n\n"
            except (VoiceContextError, ThreadBusyError) as exc:
                if str(exc) == "voice_turn_obsolete":
                    yield _chunk(admission.response_message_id, done=True)
                    yield "data: [DONE]\n\n"
                else:
                    _log_failure("replay", exc)
                    yield 'data: {"error":{"code":"voice_turn_interrupted"}}\n\n'

        return StreamingResponse(replay(), media_type="text/event-stream")
    if capture and not ui_history:
        config["configurable"]["voice_capture"] = True
    if ui_history:
        plan = None
    if plan:
        config["configurable"]["voice_plan"] = plan
    navigating = bool(plan and plan["only_navigate"])
    if navigating:
        config["configurable"]["vita_ui_reply"] = client_ui.navigation_reply(
            request.language == "en"
        )
    if short_reply:
        config["configurable"]["vita_ui_reply"] = short_reply
        if clarification:
            config["configurable"]["vita_clarification"] = True
    elif capture_order and not ui_history:
        # La confirmación sigue consultando exclusivamente la transcripción actual.
        request = request.model_copy(update={"message": capture_order})
        config["configurable"]["voice_capture_order"] = capture_order
    elif ui_history:
        from app.voice.plan_read import focused_scope, plan_reply

        english = request.language == "en"
        if scope := focused_scope(ui_history):
            await voice_store.check_current(admission)
            answer = await plan_reply(scope, record.user_id, english)
            await voice_store.check_current(admission)
        else:
            answer = client_ui.status_reply(ui_history, english)
        config["configurable"]["vita_ui_reply"] = answer
    try:
        turn = await resolve_turn(
            user_id=record.user_id,
            text=request.message,
            session=session,
            base_graph=base_graph,
            config=config,
            channel="voice",
        )
        config["recursion_limit"] = turn.recursion_limit
    except asyncio.CancelledError:
        await record_interruption("cancelled", "cancelled")
        raise
    except Exception as exc:
        await record_interruption("failed", error_code(exc))
        if str(exc) == "voice_turn_obsolete":
            return obsolete_response()
        _log_failure("resolve", exc)
        raise HTTPException(status_code=503, detail="voice_runtime_unavailable") from exc

    assert collector is not None
    attach_collector(config, collector)

    async def events():
        started = request_started
        first_token_ms = None
        text_chars = 0
        state, completed = None, False
        emitter = VoiceSentenceEmitter(request.language)
        prefix = VoicePrefix(request.language)
        next_access_check = time.monotonic() + 1
        failure: str | None = None
        pilot = None
        if getattr(settings, "vita_pilot_enabled", False):
            pilot = await pilot_context(record.user_id, record.id)
            config["configurable"]["pilot_required"] = True
            if pilot:
                config["configurable"]["pilot_screen"] = pilot["screen"]
                config["configurable"]["pilot_ready"] = pilot.get("ready")
                config["configurable"]["pilot_batch"] = pilot.get("batch") is True
        if navigating and not pilot:
            config["configurable"]["vita_ui_reply"] = client_ui.navigation_reply(
                request.language == "en", available=False
            )
        graph = AdmittedVoiceGraph(
            turn.graph, voice_store, admission, wait_timeout=settings.vita_turn_timeout
        )
        stream = graph.astream(
            {"input": request.message, "agent": turn.agent_id},
            config=config,
            stream_mode=["messages", "values"],
        )
        pending = None
        try:
            async with asyncio.timeout(settings.vita_turn_timeout):
                while True:
                    pending = asyncio.create_task(anext(stream))
                    while not pending.done():
                        await asyncio.wait({pending}, timeout=0.25)
                        # Lectura durable en otra conexión: la revocación de otra
                        # réplica cancela hasta una tool/LLM que aún no emite tokens.
                        await voice_store.check_current(admission)
                        if time.monotonic() >= next_access_check:
                            await read_catalog(record.user_id)
                            next_access_check = time.monotonic() + 1
                    try:
                        mode, chunk = pending.result()
                    except StopAsyncIteration:
                        break
                    if mode == "values":
                        state = chunk
                    elif mode == "messages":
                        lead = prefix.feed(chunk, state, config["configurable"]["voice_user_text"])
                        if lead:
                            for token in prefix.tokens():
                                await voice_store.check_current(admission)
                                if first_token_ms is None:
                                    first_token_ms = int((time.perf_counter() - started) * 1000)
                                    collector.first_token_ms = first_token_ms
                                text_chars += len(token)
                                yield _chunk(admission.response_message_id, token)
                message = _last_ai_message(state)
                if message is None:
                    raise RuntimeError("voice_stream_incomplete")
                # The graph still validates the complete response and saves it for replay.
                text = emitter.finish(
                    extract_message_text(message.content),
                    has_results=voice_turn_has_results(state),
                    allow_standalone=True,
                )
                text = prefix.finish(text)
                if text:
                    await voice_store.check_current(admission)
                    if first_token_ms is None:
                        first_token_ms = int((time.perf_counter() - started) * 1000)
                        collector.first_token_ms = first_token_ms
                    text_chars += len(text)
                    yield _chunk(admission.response_message_id, text)
                if not await voice_store.finish_admission(admission, "completed"):
                    raise VoiceContextError("voice_turn_obsolete", 409)
                completed = True
                if pilot and not short_reply and not safety_reason(message):
                    steps = voice_steps(
                        state.get("messages", [])[state.get("turn_start_index", 0):],
                        _public_actions(state, request.language),
                        batch=pilot.get("batch") is True,
                        planned=plan["steps"] if plan else None,
                    )
                    if steps:
                        await pilot_exchange("publish", record.user_id, {
                            "sessionId": record.id, "revision": pilot["revision"],
                            "planVersion": 1, "steps": steps,
                        })
                yield _chunk(admission.response_message_id, done=True)
                yield "data: [DONE]\n\n"
        except (VoiceContextError, VitaAccessError, ThreadBusyError) as exc:
            if str(exc) == "voice_turn_obsolete":
                failure = "voice_turn_obsolete"
                yield _chunk(admission.response_message_id, done=True)
                yield "data: [DONE]\n\n"
            else:
                failure = error_code(exc)
                _log_failure("generate", exc)
                if _recoverable(exc) and not text_chars:
                    yield _chunk(admission.response_message_id, _retry_text(request.language))
                    yield _chunk(admission.response_message_id, done=True)
                    yield "data: [DONE]\n\n"
                else:
                    yield 'data: {"error":{"code":"voice_turn_interrupted"}}\n\n'
        except asyncio.CancelledError:
            failure = "cancelled"
            raise
        except Exception as exc:
            failure = "provider_failure"
            _log_failure("generate", exc)
            try:
                await voice_store.check_current(admission)
                await read_catalog(record.user_id)
            except (VoiceContextError, VitaAccessError):
                # Una revocación sigue cerrando el turno sin emitir texto.
                pass
            else:
                yield _chunk(
                    admission.response_message_id, fallback_text(failure, request.language)
                )
            yield _chunk(admission.response_message_id, done=True)
            yield "data: [DONE]\n\n"
        finally:
            # Starlette cancela dentro de un CancelScope. Sin shield, ese scope
            # puede interrumpir la limpieza antes de propagar la cancelación a
            # la tool y cerrar el stream/checkpoint.
            with CancelScope(shield=True):
                if pending:
                    if not pending.done():
                        pending.cancel()
                    # También recuperar la excepción si el wrapper acabó antes
                    # del sondeo de revocación del adaptador.
                    with suppress(asyncio.CancelledError, Exception):
                        await pending
                with suppress(Exception):
                    await stream.aclose()
                if completed:
                    reason = safety_reason(_last_ai_message(state))
                    rejected = (
                        bool(reason) or (state or {}).get("guardrail", {}).get("safe") is False
                    )
                    status = (
                        "failed"
                        if reason in {"provider_failure", "empty_answer"}
                        else "rejected"
                        if rejected
                        else "completed"
                    )
                    await trace(status, reason or ("guardrail_rejected" if rejected else None))
                    await persist_turn(
                        collector.finish(
                            status=status,
                            error_code=reason or ("guardrail_rejected" if rejected else None),
                            model=turn.model,
                            message_ref=admission.response_message_id,
                            agent_id=turn.agent_id,
                        )
                    )
                else:
                    await record_interruption(
                        "cancelled"
                        if failure in (None, "cancelled", "voice_turn_obsolete")
                        else "failed",
                        failure or "voice_turn_interrupted",
                    )
            turn_routed(turn.reason, pilot=bool(pilot))
            logger.info(
                "vita_voice_turn agent=%s version=%s reason=%s "
                "first_token_ms=%s duration_ms=%s status=%s tools=%s source_count=%s "
                "language=%s text_chars=%s",
                turn.agent_id,
                turn.version_id,
                turn.reason,
                first_token_ms,
                int((time.perf_counter() - started) * 1000),
                "generated" if completed else "interrupted",
                (state or {}).get("tools_used", []),
                len((state or {}).get("data_sources", [])),
                request.language,
                text_chars,
            )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )
