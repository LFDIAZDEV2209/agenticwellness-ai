"""D0015. Evidencia cifrada independiente de los logs y del historial conversacional."""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import text

from app.db.engine import async_session
from app.safety.provider_privacy import redact_text

logger = logging.getLogger(__name__)
SECRET = re.compile(
    r"(?i)\b(?:pass(?:word|code)?|contraseña|clave|pin|otp|c[oó]digo|token|secret\w*|"
    r"bearer|authorization|tarjeta|api[_ -]?key|cvv|credencial\w*)\b|https?://|"
    r"[a-zA-Z0-9_+/=-]{24,}|(?:\d[\s-]*){6,}|@"
)
CORRECTION = re.compile(
    r"^(?:no\b|eso no\b|mejor\b|quise decir\b|corrige\b|en realidad\b|"
    r"i meant\b|actually\b|not that\b)",
    re.I,
)
STEPS = frozenset(
    [
        "observe",
        "tap",
        "open",
        "close",
        "type",
        "clear",
        "select",
        "toggle",
        "back",
        "scroll",
        "swipe",
    ]
)
ACKS = frozenset(
    [
        "changed",
        "already_selected",
        "observed",
        "unchanged",
        "blocked",
        "declined",
        "cancelled",
        "expired",
        "missing",
        "busy",
        "inactive",
        "stopped",
        "stale",
    ]
)


def digest(secret: str, purpose: str, value: str) -> str:
    if not secret:
        raise ValueError("missing_evidence_key")
    return hmac.new(
        secret.encode(), f"vita-evidence-v1:{purpose}:{value}".encode(), hashlib.sha256
    ).hexdigest()


def cipher(secret: str, category: str) -> AESGCM:
    return AESGCM(bytes.fromhex(digest(secret, "encryption", category)))


def encrypt(secret: str, category: str, identifier: str, data: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + cipher(secret, category).encrypt(nonce, data, identifier.encode())


def decrypt(secret: str, category: str, identifier: str, data: bytes) -> bytes:
    return cipher(secret, category).decrypt(data[:12], data[12:], identifier.encode())


async def store(
    secret: str,
    category: str,
    identifier: str,
    data: bytes,
    failed: bool,
    recorded_at: datetime | None = None,
) -> None:
    encrypted = encrypt(secret, category, identifier, data)
    async with async_session() as db, db.begin():
        await db.execute(
            text("""
            INSERT INTO ai.vita_evidence(id,category,failed,recorded_at,expires_at,ciphertext)
            SELECT :id,:category,:failed,stamp,deadline,:body FROM (
              SELECT CAST(:stamp AS timestamptz) AS stamp,
              CAST(:stamp AS timestamptz) + make_interval(hours => :hours) AS deadline
            ) t WHERE deadline > now()
            ON CONFLICT (id) DO NOTHING
        """),
            dict(
                id=identifier,
                category=category,
                failed=failed,
                stamp=recorded_at or datetime.now(UTC),
                hours={"audio": 720, "turn": 2160}[category],
                body=encrypted,
            ),
        )


def transcript(value: str) -> str:
    if SECRET.search(value):
        return "[reservado]"
    return redact_text(value)[:2048]


async def record_turn(
    *,
    secret,
    owner,
    session,
    ordinal,
    utterance,
    started,
    history,
    status,
    action=None,
    error=None,
    events=(),
    intent=None,
):
    """Una fila por decisión/acuse. Nunca se copian argumentos, refs, DOM ni errores crudos."""
    try:
        correction = bool(CORRECTION.match(utterance.strip()))
        steps = [
            {
                "gesture": a.get("action") if a.get("action") in STEPS else "unknown",
                "result": r.get("status") if r.get("status") in ACKS else "unknown",
            }
            for a, r in history
        ]
        if action in STEPS:
            steps.append({"gesture": action, "result": "requested"})
        tools = [
            e.name for e in events if e.kind == "tool" and re.fullmatch(r"[a-z_]{2,64}", e.name)
        ]
        failed = (
            correction
            or bool(error)
            or any(
                s["result"] not in {"changed", "already_selected", "observed", "requested"}
                for s in steps
            )
        )
        payload = dict(
            user=digest(secret, "user", owner),
            session=digest(secret, "session", session),
            ordinal=ordinal,
            transcript=transcript(utterance),
            correction=correction,
            intent=intent or (tools[0] if tools else "ui" if steps else "conversation"),
            steps=steps,
            tools=tools,
            result=status,
            error=error if error and re.fullmatch(r"[a-z_]{2,64}", error) else None,
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
        key = digest(secret, "turn", f"{session}:{ordinal}:{len(history)}:{status}")
        async with asyncio.timeout(2):
            await store(
                secret, "turn", key, json.dumps(payload, ensure_ascii=False).encode(), failed
            )
    except Exception as exc:
        logger.warning("vita_evidence_unavailable type=%s", type(exc).__name__)


async def purge():
    async with async_session() as db, db.begin():
        await db.execute(text("DELETE FROM ai.vita_evidence WHERE expires_at <= now()"))


@asynccontextmanager
async def expiry_worker():
    async def run():
        while True:
            try:
                async with asyncio.timeout(30):
                    await purge()
            except Exception as exc:
                logger.error("vita_evidence_purge_failed type=%s", type(exc).__name__)
            await asyncio.sleep(300)

    task = asyncio.create_task(run(), name="vita-evidence-expiry")
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
