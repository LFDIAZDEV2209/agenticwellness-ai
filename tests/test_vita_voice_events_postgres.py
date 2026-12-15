"""Ingesta, aislamiento, caducidad y migración de eventos de voz en PostgreSQL aislado."""

import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from alembic import command
from app.api.deps import get_db_session
from app.api.main import create_app
from app.core.config import get_settings
from app.db.models import VitaVoiceEvent
from app.observability import voice_events
from app.voice.context import sign_context
from app.voice.store import VitaVoiceSession, VitaVoiceTurn
from tests.test_vita_history_postgres import isolated_test_url

PREVIOUS, REVISION = "aba01c5ed918", "c4e81b7d2f90"
URL = "/internal/vita/observability/events"
SECRET = "s" * 32
PHRASE = "me duele la cabeza desde ayer"


def alembic_config(url: str) -> Config:
    root = Path(__file__).resolve().parents[1]
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


@pytest.fixture(scope="module")
def database():
    """Base propia con la cadena de migraciones completa; se borra al terminar."""
    base = make_url(isolated_test_url())
    name = f"vita_events_test_{uuid4().hex[:12]}"
    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    with admin.connect() as sql:
        sql.execute(text(f"CREATE DATABASE {name}"))
    url = base.set(database=name).render_as_string(hide_password=False)
    try:
        own = create_engine(url)
        with own.begin() as sql:
            sql.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        own.dispose()
        command.upgrade(alembic_config(url), "head")
        yield url
    finally:
        with admin.connect() as sql:
            sql.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
        admin.dispose()


@pytest.fixture
async def rig(database, monkeypatch):
    engine = create_async_engine(database)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    settings = get_settings()
    for name, value in {
        "internal_api_key": "key",
        "vita_observability_enabled": True,
        "vita_voice_context_secret": SECRET,
        "vita_qa_user_ids": "",
    }.items():
        monkeypatch.setattr(settings, name, value)

    async def db():
        async with sessions() as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_db_session] = db
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers={"X-Internal-Key": "key"}
    ) as client:
        yield client, sessions, app
    await engine.dispose()


async def open_session(sessions, *, expires=timedelta(minutes=10), revoked=False, turns=()):
    record = VitaVoiceSession(
        id=str(uuid4()),
        user_id=str(uuid4()),
        thread_id="hilo",
        conversation_id=uuid4().hex,
        agent_id="vita",
        language="es",
        expires_at=datetime.now(UTC) + expires,
        revoked=revoked,
    )
    async with sessions() as db:
        db.add(record)
        await db.flush()
        db.add_all(
            VitaVoiceTurn(
                session_id=record.id,
                ordinal=ordinal,
                provider_turn=provider,
                prefix_hash="0" * 64,
                status="completed",
                response_message_id=f"m{ordinal}",
            )
            for ordinal, provider in turns
        )
        await db.commit()
    return record


def event(stage="card_shown", code="shown", **changes):
    return {"id": str(uuid4()), "stage": stage, "code": code, "seq": 0, **changes}


def phone(record, *events, **changes):
    return {
        "source": "app",
        "sessionId": record.id,
        "userId": record.user_id,
        "events": list(events),
        **changes,
    }


def proxy(record, *events, expires=None, **changes):
    deadline = expires if expires is not None else int(time.time()) + 600
    return {
        "source": "api",
        "sessionToken": sign_context(record.id, deadline, SECRET),
        "events": list(events),
        **changes,
    }


async def stored(sessions, record):
    async with sessions() as db:
        query = select(VitaVoiceEvent).where(VitaVoiceEvent.session_id == record.id)
        return (await db.scalars(query)).all()


async def test_evento_del_telefono_queda_en_el_ultimo_turno(rig, monkeypatch):
    client, sessions, _ = rig
    record = await open_session(sessions, turns=[(1, 1), (2, 2)])
    monkeypatch.setattr(get_settings(), "vita_qa_user_ids", record.user_id)
    sent = event(screen="wellness-diet", tool="record_meal", elapsedMs=812)
    body = phone(record, sent, event(code=PHRASE), event("connection", "lost"), release="1.8.0")

    response = await client.post(URL, json=body)
    assert response.status_code == 202 and response.json() == {"accepted": 2, "discarded": 1}
    again = await client.post(URL, json=body)
    assert again.json() == {"accepted": 0, "discarded": 3}

    rows = {row.stage: row for row in await stored(sessions, record)}
    card = rows["card_shown"]
    assert (card.id, card.ordinal, card.elapsed_ms) == (sent["id"], 2, 812)
    assert (card.screen, card.tool, card.release) == ("wellness-diet", "record_meal", "1.8.0")
    assert (card.source, card.language, card.qa) == ("app", "es", True)
    assert rows["connection"].ordinal is None


async def test_sesion_ajena_e_inexistente_son_indistinguibles(rig):
    client, sessions, _ = rig
    record = await open_session(sessions)
    foreign = await client.post(URL, json=phone(record, event(), userId=str(uuid4())))
    missing = await client.post(URL, json=phone(record, event(), sessionId=str(uuid4())))
    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json()
    assert await stored(sessions, record) == []


async def test_sesion_cerrada_solo_admite_el_cierre(rig):
    client, sessions, _ = rig
    for record in (
        await open_session(sessions, revoked=True),
        await open_session(sessions, expires=timedelta(minutes=-1)),
    ):
        body = phone(record, event(), event("session_close", "user_closed"))
        assert (await client.post(URL, json=body)).json() == {"accepted": 1, "discarded": 1}
        assert [row.stage for row in await stored(sessions, record)] == ["session_close"]
    old = await open_session(sessions, expires=timedelta(minutes=-6))
    late = await client.post(URL, json=phone(old, event("session_close", "expired")))
    assert late.status_code == 404


async def test_proxy_resuelve_sesion_y_turno(rig):
    client, sessions, _ = rig
    record = await open_session(sessions, turns=[(1, 4), (2, 4), (3, 5)])
    aborted = event("proxy", "client_aborted", elapsedMs=5200)
    await client.post(URL, json=proxy(record, aborted, providerTurn=4, ordinal=1))
    await client.post(URL, json=proxy(record, event("proxy", "completed"), providerTurn=4))
    await client.post(URL, json=proxy(record, event("proxy", "timeout"), providerTurn=9))
    just_expired = proxy(
        record, event("proxy", "incomplete"), providerTurn=5, expires=int(time.time()) - 30
    )
    await client.post(URL, json=just_expired)
    assert {row.code: row.ordinal for row in await stored(sessions, record)} == {
        "client_aborted": 1,
        "completed": 2,
        "timeout": None,
        "incomplete": 3,
    }


async def test_reintentos_y_reenvios_no_duplican(rig):
    client, sessions, _ = rig
    record = await open_session(sessions, turns=[(1, 1)])
    # El proveedor reintenta: peticiones distintas, con identificador nuevo.
    for code in ("timeout", "timeout", "completed"):
        await client.post(URL, json=proxy(record, event("proxy", code), providerTurn=1))
    # El teléfono numera gestos iguales y reenvía el lote con otros identificadores.
    for _ in range(2):
        taps = [event("gesture", "changed", seq=seq) for seq in (0, 1)]
        await client.post(URL, json=phone(record, *taps))
    rows = sorted((r.stage, r.code, r.seq) for r in await stored(sessions, record))
    assert rows == [
        ("gesture", "changed", 0),
        ("gesture", "changed", 1),
        ("proxy", "completed", 0),
        ("proxy", "timeout", 0),
    ]

    # El mismo evento reenviado tras empezar otro turno conserva el original.
    sent = event()
    await client.post(URL, json=phone(record, sent))
    async with sessions() as db:
        db.add(
            VitaVoiceTurn(
                session_id=record.id,
                ordinal=2,
                provider_turn=2,
                prefix_hash="0" * 64,
                status="running",
                response_message_id="m2",
            )
        )
        await db.commit()
    assert (await client.post(URL, json=phone(record, sent))).json()["accepted"] == 0
    cards = [r for r in await stored(sessions, record) if r.stage == "card_shown"]
    assert [(r.id, r.ordinal) for r in cards] == [(sent["id"], 1)]


async def test_turno_rechazado_422_se_guarda_sin_colgarlo_del_anterior(rig):
    """El 422 no crea turno y el proveedor repite el contador del turno anterior."""
    client, sessions, _ = rig
    record = await open_session(sessions, turns=[(1, 7)])
    for counter in (7, 7, 7, 8):  # tres intentos del mismo turno y después otro
        token = proxy(record)["sessionToken"]
        await voice_events.record_ai_events(
            {
                "sessionToken": token,
                "providerTurn": counter,
                "events": [event("admission", "request_validation", elapsedMs=3)],
            },
            session_factory=sessions,
        )
        rejected = event("proxy", "upstream_rejected", reason="request_validation")
        await client.post(URL, json=proxy(record, rejected, providerTurn=counter))
    rows = await stored(sessions, record)
    assert {r.ordinal for r in rows} == {None}
    assert {r.reason for r in rows} == {None, "request_validation"}
    assert sorted((r.source, r.code, r.provider_turn) for r in rows) == [
        ("ai", "request_validation", 7),
        ("ai", "request_validation", 8),
        ("api", "upstream_rejected", 7),
        ("api", "upstream_rejected", 8),
    ]
    async with sessions() as db:
        assert await db.scalar(text("SELECT count(*) FROM ai.vita_turns")) == 0


async def test_turno_obsoleto_o_de_sesion_cerrada_se_guarda(rig):
    _, sessions, _ = rig
    record = await open_session(sessions, revoked=True, turns=[(1, 1), (2, 1)])
    for changes in (
        {"ordinal": 1, "events": [event("admission", "obsolete")]},
        {"events": [event("admission", "voice_session_inactive")]},
    ):
        await voice_events.record_ai_events(
            {"sessionId": record.id, "providerTurn": 1, **changes}, session_factory=sessions
        )
    assert {r.code: r.ordinal for r in await stored(sessions, record)} == {
        "obsolete": 1,
        "voice_session_inactive": None,
    }


async def test_registro_de_la_ia_nunca_lanza(rig, monkeypatch, caplog):
    _, sessions, _ = rig
    record = await open_session(sessions)

    def broken():
        raise SQLAlchemyError(PHRASE)

    good = {"sessionId": record.id, "events": [event("admission", "run")]}
    await voice_events.record_ai_events(good, session_factory=broken)
    await voice_events.record_ai_events({"sessionId": PHRASE}, session_factory=sessions)
    assert "vita_voice_events_failed" in caplog.text and PHRASE not in caplog.text
    monkeypatch.setattr(get_settings(), "vita_observability_enabled", False)
    await voice_events.record_ai_events(good, session_factory=sessions)
    assert await stored(sessions, record) == []


async def test_contexto_falso_no_se_liga_a_ninguna_sesion(rig):
    client, sessions, _ = rig
    record = await open_session(sessions)
    rejected = event("proxy", "invalid_context")
    body = {
        "source": "api",
        "sessionToken": sign_context(record.id, int(time.time()) + 600, "x" * 32),
        "events": [rejected, event("publish", "published")],
    }
    assert (await client.post(URL, json=body)).json() == {"accepted": 1, "discarded": 1}
    async with sessions() as db:
        row = await db.get(VitaVoiceEvent, rejected["id"])
        assert (row.session_id, row.ordinal, row.code) == (None, None, "invalid_context")


async def test_perdidas_se_suman_sin_sesion_y_sin_contarse_dos_veces(rig):
    client, sessions, _ = rig
    first, second = (event("capture", "lost", amount=n) for n in (12, 5))

    async def send(lost):
        body = {"source": "api", "sessionToken": "invalid", "events": [lost]}
        return (await client.post(URL, json=body)).json()

    assert (await send(first))["accepted"] == 1
    # La respuesta se perdió y quien emite repite el mismo aviso.
    assert (await send(first))["accepted"] == 0
    assert (await send(second))["accepted"] == 1
    async with sessions() as db:
        rows = [await db.get(VitaVoiceEvent, lost["id"]) for lost in (first, second)]
    assert [(r.session_id, r.ordinal, r.amount) for r in rows] == [
        (None, None, 12),
        (None, None, 5),
    ]


async def test_interruptor_clave_y_sobre_invalido(rig, monkeypatch, caplog):
    client, sessions, _ = rig
    caplog.set_level(logging.DEBUG)
    record = await open_session(sessions)
    invalid = await client.post(URL, json=phone(record, event(), release=PHRASE))
    assert invalid.status_code == 422
    assert PHRASE not in invalid.text and PHRASE not in caplog.text
    await client.post(URL, json=phone(record, event(code=PHRASE)))
    assert PHRASE not in caplog.text
    no_key = await client.post(URL, json=phone(record, event()), headers={"X-Internal-Key": "no"})
    assert no_key.status_code == 401
    monkeypatch.setattr(get_settings(), "vita_observability_enabled", False)
    assert (await client.post(URL, json=phone(record, event()))).status_code == 404
    assert await stored(sessions, record) == []


async def test_almacen_caido_o_lento_responde_503(rig, monkeypatch):
    client, sessions, app = rig
    record = await open_session(sessions)

    class Broken:
        async def get(self, *_):
            raise SQLAlchemyError(PHRASE)

    class Slow:
        async def get(self, *_):
            await asyncio.sleep(5)

    monkeypatch.setattr(voice_events, "_WRITE_TIMEOUT_SECONDS", 0.05)
    for fake in (Broken(), Slow()):
        app.dependency_overrides[get_db_session] = lambda fake=fake: fake
        response = await client.post(URL, json=phone(record, event()))
        assert response.status_code == 503 and PHRASE not in response.text


async def test_tope_por_sesion(rig, monkeypatch):
    client, sessions, _ = rig
    monkeypatch.setattr(voice_events, "MAX_EVENTS_PER_SESSION", 3)
    record = await open_session(sessions)
    first = await client.post(URL, json=phone(record, event(), event(seq=1)))
    second = await client.post(URL, json=phone(record, event(seq=2), event(seq=3)))
    assert first.json()["accepted"] == 2 and second.json() == {"accepted": 1, "discarded": 1}


async def test_caduca_a_los_90_dias_y_con_su_sesion(rig):
    client, sessions, _ = rig
    record = await open_session(sessions)
    await client.post(URL, json=phone(record, event()))
    async with sessions() as db:
        await voice_events.purge_expired(db, now=datetime.now(UTC) + timedelta(days=89))
        assert len(await stored(sessions, record)) == 1
        await voice_events.purge_expired(db, now=datetime.now(UTC) + timedelta(days=91))
    assert await stored(sessions, record) == []

    await client.post(URL, json=phone(record, event()))
    async with sessions() as db:
        with pytest.raises(IntegrityError, match="vita_event_log_append_only"):
            await db.execute(text("UPDATE ai.vita_voice_events SET code = code"))
        await db.rollback()
        await db.delete(await db.get(VitaVoiceSession, record.id))
        await db.commit()
    assert await stored(sessions, record) == []


def test_migracion_reversible_sin_identidad(database):
    cfg = alembic_config(database)
    engine = create_engine(database)

    def columns():
        with engine.connect() as sql:
            inspector = inspect(sql)
            if "vita_voice_events" not in inspector.get_table_names(schema="ai"):
                return None
            return {c["name"] for c in inspector.get_columns("vita_voice_events", schema="ai")}

    try:
        command.downgrade(cfg, PREVIOUS)
        assert columns() is None
        command.upgrade(cfg, REVISION)
        assert columns() == set(VitaVoiceEvent.__table__.columns.keys())
        assert not columns() & {"user_id", "patient_id", "thread_id", "conversation_id"}
    finally:
        command.upgrade(cfg, "head")
        engine.dispose()
