"""Captura de las etapas de la IA en un turno de voz.

Las etapas se apuntan en memoria y se escriben en otra tarea cuando el turno ya
terminó: nada espera a la base de datos. La ruta de voz solo declara
`CapturedVoiceRoute` y avisa de la admisión; el cierre llega desde `persist_turn`.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

from fastapi import HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from app.core.config import get_settings
from app.observability.voice_events import STAGES, record_ai_events
from app.vita.capture import VITA_CAPTURE_TOOL_NAMES

logger = logging.getLogger(__name__)

# Con la base de datos parada se pierden eventos, no memoria.
_MAX_PENDING = 100
_pending: set[asyncio.Task] = set()
# Eventos perdidos por esta instancia que la tabla aún no conoce.
_lost = 0
_current: ContextVar[TurnCapture | None] = ContextVar("vita_voice_capture", default=None)

# Los bloqueos clínicos se guardan sin decir cuál: el tema ya es un dato de salud.
_CLINICAL = frozenset(
    {"clinical_topic", "clinical_output", "emergency_local", "emergency_us", "symptom_report"}
)


# Del diagnóstico de `client_ui.binding_mismatch` se guardan tres datos de lista cerrada.
_MISMATCH = re.compile(r"\bid=([a-z]+):\d+ .*\bprefix=([a-z]+) .*\bmatch=([a-z]+)\Z")


class TurnCapture:
    """Etapas de una petición de voz. Los tiempos cuentan desde que entró en la IA."""

    def __init__(self, token: str, provider_turn: int | None) -> None:
        self._started = time.perf_counter()
        self._token = token
        self._provider_turn = provider_turn
        self.ordinal: int | None = None
        self._events: list[dict[str, Any]] = []
        self._closed = False

    def mark(
        self, stage: str, code: str, *, reason: str | None = None, elapsed_ms: int | None = None
    ) -> None:
        if elapsed_ms is None:
            elapsed_ms = int((time.perf_counter() - self._started) * 1000)
        self._events.append(
            {
                "id": str(uuid4()),
                "stage": stage,
                "code": code,
                "reason": reason,
                "seq": sum(e["stage"] == stage and e["code"] == code for e in self._events),
                "elapsedMs": max(0, elapsed_ms),
            }
        )

    def admitted(self, action: str, ordinal: int) -> None:
        self.ordinal = ordinal
        self.mark("admission", action)

    def rejected(self, exc: Exception) -> None:
        self.mark("admission", _rejection_code(exc))

    def flush(self) -> None:
        """Entrega lo apuntado a una tarea suelta, una sola vez."""
        if self._closed or not self._events:
            return
        self._closed = True
        if len(_pending) >= _MAX_PENDING:
            logger.warning("vita_voice_capture_dropped count=%d", len(self._events))
            _add_lost(len(self._events))
            return
        task = asyncio.create_task(
            _store(
                {
                    "sessionToken": self._token,
                    "providerTurn": self._provider_turn,
                    "ordinal": self.ordinal,
                    "release": get_settings().vita_release or None,
                    "events": self._events,
                }
            ),
            name="vita-voice-capture",
        )
        _pending.add(task)
        task.add_done_callback(_pending.discard)


def _add_lost(count: int) -> None:
    global _lost
    _lost += count


async def _store(batch: dict[str, Any]) -> None:
    """Escribe el turno y, si la base de datos responde, también lo perdido hasta ahora."""
    global _lost
    if not await record_ai_events(batch):
        _add_lost(len(batch["events"]))
        return
    if not _lost:
        return
    amount, _lost = min(_lost, 1_000_000), 0
    lost = {"id": str(uuid4()), "stage": "capture", "code": "lost", "seq": 0, "amount": amount}
    # Sin sesión: las pérdidas son de la instancia, no de este turno.
    if not await record_ai_events(
        {"sessionToken": "invalid", "release": batch["release"], "events": [lost]}
    ):
        _add_lost(amount)


def _rejection_code(exc: Exception) -> str:
    if isinstance(exc, RequestValidationError):
        return "request_validation"
    if isinstance(exc, HTTPException):
        if exc.status_code == 429:
            return "rate_limited"
        if exc.detail in STAGES["admission"]["fail"]:
            return exc.detail
    return "rejected"


def turn_admitted(action: str, ordinal: int) -> None:
    if capture := _current.get():
        capture.admitted(action, ordinal)


def ui_return_rejected(code: str, detail: str, ordinal: int) -> None:
    """Retorno de pantalla que no pasó la comprobación. La respuesta fue un 200 hablado."""
    if capture := _current.get():
        found = _MISMATCH.search(detail)
        capture.ordinal = ordinal
        capture.mark(
            "ui_return", code, reason="_".join(found.groups()) if found else detail or None
        )


def pilot_unavailable(reason: str) -> None:
    """La API no pudo leer la sesión del piloto: Vita contesta sin mover la pantalla."""
    if capture := _current.get():
        capture.mark("pilot_context", "unavailable", reason=reason)


def turn_routed(reason: str, *, pilot: bool) -> None:
    """Por qué ruta se resolvió el turno y si el teléfono podía mover la pantalla."""
    if capture := _current.get():
        code = reason if reason in STAGES["route"]["ok"] else "other"
        capture.mark("route", code, reason="pilot" if pilot else "no_pilot")


def step_sent(action: str | None) -> None:
    """Paso enviado al teléfono. Mirar la pantalla no cumple una orden: se cuenta aparte."""
    if capture := _current.get():
        if action == "published":
            code = action
        else:
            code = "screen_look" if action in {"observe", "read"} else "screen"
        capture.mark("step", code)


def _lookup_kind(tool: str) -> str:
    """Clase de herramienta. Su nombre diría qué dato de salud se consultó."""
    if tool == "retrieve_knowledge":
        return "knowledge"
    if tool.startswith(("get_my_", "list_my_", "read_my_", "get_patient_")):
        return "personal_read"
    return "capture" if tool in VITA_CAPTURE_TOOL_NAMES else "other"


def turn_closed(
    *,
    status: str,
    error_code: str | None,
    first_token_ms: int | None,
    latency_ms: int,
    tools: Iterable[str] = (),
) -> None:
    """Cierre del turno según su traza. Fuera de una petición de voz no hace nada."""
    if capture := _current.get():
        if first_token_ms is not None:
            capture.mark("first_token", "spoken", elapsed_ms=first_token_ms)
        for kind in sorted({_lookup_kind(tool) for tool in tools}):
            capture.mark("lookup", kind)
        reason = "clinical_guard" if error_code in _CLINICAL else error_code
        capture.mark("answer", status, reason=reason, elapsed_ms=latency_ms)


class CapturedVoiceRoute(APIRoute):
    """Abre la captura, anota el rechazo y la entrega al terminar la respuesta."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def captured(request: Request) -> Response:
            token = request.headers.get("x-vita-session")
            if not get_settings().vita_observability_enabled or not token:
                return await handler(request)
            turn = request.headers.get("x-vita-turn", "")
            capture = TurnCapture(
                token, int(turn) if turn.isascii() and turn.isdigit() and len(turn) < 8 else None
            )
            _current.set(capture)
            try:
                response = await handler(request)
            except Exception as exc:
                # Sin credencial de servicio no se escribe nada.
                if getattr(exc, "status_code", None) != 401:
                    capture.rejected(exc)
                    capture.flush()
                raise
            if hasattr(response, "body_iterator"):
                response.body_iterator = _flush_after(response.body_iterator, capture)
            else:
                capture.flush()
            return response

        return captured


async def _flush_after(stream: AsyncIterator, capture: TurnCapture) -> AsyncIterator:
    try:
        async for chunk in stream:
            yield chunk
    finally:
        try:
            # El cierre del turno ocurre al cerrar el flujo interior, también en un corte.
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()
        finally:
            capture.flush()
