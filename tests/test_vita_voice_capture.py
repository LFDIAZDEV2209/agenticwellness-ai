"""Etapas que deja un turno por la ruta de voz, con transporte y almacén simulados."""

import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from app.core.config import get_settings
from app.observability import voice_capture
from app.observability.voice_events import AiVoiceEventBatch, accepted_events
from app.vita import pilot
from tests.test_vita_voice import OBSERVED, post, rig, ui_call  # noqa: F401

PHRASE = "me duele la cabeza desde ayer"


@pytest.fixture
def saved(monkeypatch):
    batches = []

    async def record(batch):
        batches.append(batch)
        return True

    monkeypatch.setattr(get_settings(), "vita_observability_enabled", True)
    monkeypatch.setattr(get_settings(), "vita_release", "003bbc7")
    monkeypatch.setattr(voice_capture, "record_ai_events", record)
    monkeypatch.setattr(voice_capture, "_lost", 0)
    return batches


async def settle():
    while voice_capture._pending:
        await asyncio.gather(*voice_capture._pending)


def stages(batch):
    """Lo que se guardaría de verdad: pasa por el mismo catálogo que la ingesta."""
    events = accepted_events(AiVoiceEventBatch.model_validate(batch))
    assert len(events) == len(batch["events"])
    return [(e.stage, e.code, e.reason) for e in events]


async def test_turno_completo(rig, saved):  # noqa: F811
    assert (await post(rig)).status_code == 200
    await settle()
    [batch] = saved
    assert stages(batch) == [
        ("admission", "run", None),
        ("first_token", "spoken", None),
        ("answer", "completed", None),
        ("route", "explicit", "no_pilot"),
    ]
    assert (batch["ordinal"], batch["providerTurn"], batch["release"]) == (1, 1, "003bbc7")
    assert "Hola" not in str(batch) and "Respuesta" not in str(batch)


async def test_422_deja_registro_sin_ordinal_ni_contenido(rig, saved):  # noqa: F811
    response = await post(rig, {"stream": True, "messages": [{"role": PHRASE, "content": PHRASE}]})
    assert response.status_code == 422
    await settle()
    [batch] = saved
    assert stages(batch) == [("admission", "request_validation", None)]
    assert (batch["ordinal"], batch["providerTurn"]) == (None, 1)
    assert PHRASE not in str(batch)


async def test_rechazo_por_sesion_cerrada(rig, saved):  # noqa: F811
    rig.store.record.revoked = True
    assert (await post(rig)).status_code == 403
    await settle()
    assert stages(saved[0]) == [("admission", "voice_session_inactive", None)]


@pytest.mark.parametrize(
    "change,code,reason",
    [
        ("args", "invalid_ui_binding", "foreign_same_args"),
        ("repeated", "ui_step_not_pending", "foreign_same_none"),
        ("pair", "invalid_ui_pair", None),
    ],
)
async def test_retorno_de_pantalla_rechazado(rig, ui_call, saved, change, code, reason):  # noqa: F811
    request, call = await ui_call()
    await settle()
    saved.clear()
    # El proveedor cambia siempre el identificador: por sí solo no es un rechazo.
    call["id"] = "toolu_" + "S" * 24
    if change == "args":
        call["function"]["arguments"] = '{"action":"read","ref":"z9"}'
    calls = [call, call] if change == "pair" else [call]
    request["messages"].extend(
        [
            {"role": "assistant", "content": PHRASE, "tool_calls": calls},
            {"role": "tool", "content": OBSERVED, "tool_call_id": call["id"]},
        ]
    )
    if change == "repeated":
        rig.store.receipts[1].pending_step = None
    assert (await post(rig, request)).status_code == 200
    await settle()
    assert stages(saved[0]) == [("ui_return", code, reason)]
    assert saved[0]["ordinal"] == 1
    assert PHRASE not in str(saved) and call["id"] not in str(saved)


@pytest.mark.parametrize(
    "detail,reason",
    [
        (
            "step=0 id=own:40 hex=yes kind=- prefix=changed args=action:s extra=0 match=prefix",
            "own_changed_prefix",
        ),
        (
            "step=1 id=cut:39 hex=no kind=- prefix=same args=empty extra=2 match=args",
            "cut_same_args",
        ),
        ("unreadable", "unreadable"),
        # Un formato nuevo del diagnóstico no pierde el fallo.
        (f"id=own:40 {PHRASE}", "unknown"),
    ],
)
def test_diagnostico_de_la_firma_se_reduce_a_lista_cerrada(detail, reason):
    capture = voice_capture.TurnCapture("token", 1)
    reset = voice_capture._current.set(capture)
    try:
        voice_capture.ui_return_rejected("invalid_ui_binding", detail, 1)
    finally:
        voice_capture._current.reset(reset)
    sent = {"sessionToken": "token", "events": capture._events}
    assert stages(sent) == [("ui_return", "invalid_ui_binding", reason)]


@pytest.mark.parametrize(
    "answer,reason",
    [((500, None), "upstream_error"), (TimeoutError(), "transport"), ((204, None), None)],
)
async def test_orden_sin_piloto_no_parece_completa(rig, saved, monkeypatch, answer, reason):  # noqa: F811
    """Un despliegue de la API en mitad de la llamada: Vita contesta, pero no mueve la pantalla."""
    monkeypatch.setattr(get_settings(), "vita_pilot_enabled", True)
    monkeypatch.setattr(pilot, "_post", AsyncMock(side_effect=[answer] * 4))
    assert (await post(rig)).status_code == 200
    await settle()
    found = stages(saved[0])
    failures = [s for s in found if s[0] == "pilot_context"]
    assert ("answer", "completed", None) in found
    assert failures == ([("pilot_context", "unavailable", reason)] if reason else [])
    assert saved[0]["ordinal"] == 1


async def test_turno_obsoleto_al_admitir(rig, saved):  # noqa: F811
    await post(rig)
    rig.store.receipts[1].status = "superseded"
    assert (await post(rig)).status_code == 200
    await settle()
    assert stages(saved[1]) == [("admission", "obsolete", None)]
    assert saved[1]["ordinal"] == 1


async def test_corte_del_cliente_tras_empezar(rig, saved):  # noqa: F811
    """El cierre del flujo interior se apunta antes de entregar la captura."""
    capture = voice_capture.TurnCapture("token", 1)
    voice_capture._current.set(capture)

    async def speaking():
        try:
            yield "uno"
            yield "dos"
        finally:
            voice_capture.turn_closed(
                status="cancelled", error_code="cancelled", first_token_ms=5, latency_ms=9
            )

    stream = voice_capture._flush_after(speaking(), capture)
    assert await anext(stream) == "uno"
    await stream.aclose()
    await settle()
    assert stages(saved[0]) == [
        ("first_token", "spoken", None),
        ("answer", "cancelled", "cancelled"),
    ]


@pytest.mark.parametrize(
    ("code", "reason"),
    [("symptom_report", "clinical_guard"), ("engine_decision", "engine_decision")],
)
async def test_bloqueo_clinico_no_revela_el_tema(saved, code, reason):
    capture = voice_capture.TurnCapture("token", 1)
    voice_capture._current.set(capture)
    voice_capture.turn_closed(
        status="rejected", error_code=code, first_token_ms=None, latency_ms=7392
    )
    capture.flush()
    await settle()
    assert stages(saved[0]) == [("answer", "rejected", reason)]


async def test_almacen_lento_no_retrasa_el_turno(rig, saved, monkeypatch):  # noqa: F811
    release = asyncio.Event()

    async def stuck(_):
        await release.wait()

    monkeypatch.setattr(voice_capture, "record_ai_events", stuck)
    started = time.perf_counter()
    assert "Respuesta uno" in (await post(rig)).text
    assert time.perf_counter() - started < 5 and voice_capture._pending
    release.set()
    await settle()


async def test_sin_credencial_o_apagado_no_registra(rig, saved, monkeypatch):  # noqa: F811
    denied = await post(rig, headers={**rig.headers, "Authorization": "Bearer no"})
    assert denied.status_code == 401
    monkeypatch.setattr(get_settings(), "vita_observability_enabled", False)
    assert (await post(rig)).status_code == 200
    await settle()
    assert saved == []


async def test_lo_perdido_se_cuenta_cuando_la_base_vuelve(saved, monkeypatch):
    def turn():
        capture = voice_capture.TurnCapture("token", 1)
        capture.mark("admission", "run")
        capture.mark("first_token", "spoken")
        capture.flush()

    record, down = voice_capture.record_ai_events, True

    async def unstable(batch):
        return False if down else await record(batch)

    monkeypatch.setattr(voice_capture, "record_ai_events", unstable)
    with monkeypatch.context() as full:
        full.setattr(voice_capture, "_MAX_PENDING", 0)
        turn()
    turn()
    await settle()
    assert saved == []

    down = False
    turn()
    await settle()
    turn()
    await settle()
    assert [len(batch["events"]) for batch in saved] == [2, 1, 2]
    assert stages(saved[1]) == [("capture", "lost", None)]
    assert saved[1]["events"][0]["amount"] == 4


async def test_paso_de_pantalla_enviado(rig, ui_call, saved):  # noqa: F811
    """Mirar la pantalla no cumple la orden, así que no se confunde con actuar."""
    await ui_call()
    await settle()
    assert ("step", "screen_look", None) in stages(saved[0])


@pytest.mark.parametrize(
    "mark,expected",
    [
        (lambda: voice_capture.step_sent("scroll"), [("step", "screen", None)]),
        (lambda: voice_capture.step_sent("published"), [("step", "published", None)]),
        (
            lambda: voice_capture.turn_routed("general", pilot=True),
            [("route", "general", "pilot")],
        ),
        (
            lambda: voice_capture.turn_routed(PHRASE, pilot=False),
            [("route", "other", "no_pilot")],
        ),
        (
            lambda: voice_capture.turn_closed(
                status="completed",
                error_code=None,
                first_token_ms=None,
                latency_ms=1,
                tools=["retrieve_knowledge", "get_my_vitals", "get_my_medications", "record_meal"],
            ),
            [
                ("lookup", "capture", None),
                ("lookup", "knowledge", None),
                ("lookup", "personal_read", None),
                ("answer", "completed", None),
            ],
        ),
    ],
)
def test_como_se_resolvio_la_orden(mark, expected):
    capture = voice_capture.TurnCapture("token", 1)
    reset = voice_capture._current.set(capture)
    try:
        mark()
    finally:
        voice_capture._current.reset(reset)
    assert stages({"sessionToken": "token", "events": capture._events}) == expected
    assert PHRASE not in str(capture._events) and "vitals" not in str(capture._events)


@pytest.mark.parametrize("status,published", [(200, True), (409, False)])
async def test_plan_publicado_solo_si_la_api_lo_acepta(monkeypatch, status, published):
    monkeypatch.setattr(pilot, "_post", AsyncMock(return_value=(status, {"revision": 2})))
    capture = voice_capture.TurnCapture("token", 1)
    reset = voice_capture._current.set(capture)
    try:
        await pilot.pilot_exchange("publish", "user", {})
    finally:
        voice_capture._current.reset(reset)
    assert [e["code"] for e in capture._events] == (["published"] if published else [])
