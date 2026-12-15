import json
import time
from unittest.mock import AsyncMock

import pytest
from cryptography.exceptions import InvalidTag

from app.voice import evidence as ev


def test_isolation():
    blob = ev.encrypt("fixture", "turn", "a", b"private")
    assert b"private" not in blob
    assert ev.decrypt("fixture", "turn", "a", blob) == b"private"
    for category, key in [("audio", "a"), ("turn", "b")]:
        with pytest.raises(InvalidTag):
            ev.decrypt("fixture", category, key, blob)


@pytest.mark.parametrize(
    "value",
    [
        "mi contraseña es abc",
        "Bearer secret",
        "user@example.com",
        "https://example.com",
        "pin 1234",
    ],
)
def test_no_secrets(value):
    assert ev.transcript(value) == "[reservado]"


@pytest.mark.asyncio
async def test_correction(monkeypatch):
    sink = AsyncMock()
    monkeypatch.setattr(ev, "store", sink)
    await ev.record_turn(
        secret="fixture",
        owner="private-owner",
        session="private-session",
        ordinal=2,
        utterance="No, eso no",
        started=time.perf_counter() - 0.5,
        history=[({"action": "tap", "value": "private"}, {"status": "changed", "view": "private"})],
        status="completed",
    )
    _, _, _, data, failed = sink.await_args.args
    row = json.loads(data)
    assert failed and row["correction"] and row["latency_ms"] >= 500
    assert row["steps"] == [{"gesture": "tap", "result": "changed"}]
    assert b"private" not in data and row["intent"] == "ui"
