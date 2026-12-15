from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from app.voice import audio


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["closed", "expired", "before", "off", "mismatch", "redirect", "oversize", "private", "live"],
)
async def test_audio(monkeypatch, case):
    now = datetime.now(UTC)
    start = now - timedelta(days=31 if case == "expired" else 1)
    if case != "off":
        monkeypatch.setenv(
            "VITA_AUDIO_ARCHIVE_FROM",
            (now if case == "before" else now - timedelta(days=40)).isoformat(),
        )
    else:
        monkeypatch.delenv("VITA_AUDIO_ARCHIVE_FROM", raising=False)
    record = SimpleNamespace(
        id="local",
        conversation_id="external",
        agent_id="agent",
        runtime_mode="vita",
        version_id="other" if case == "mismatch" else "pin",
        revoked=case != "live",
        expires_at=now + timedelta(minutes=1),
        created_at=start,
    )
    monkeypatch.setattr(
        audio,
        "get_settings",
        lambda: SimpleNamespace(
            provider_privacy_block_external_voice=case == "private",
            elevenlabs_api_key="fixture",
            vita_elevenlabs_agent_id="agent",
            vita_elevenlabs_version_id="pin",
            elevenlabs_base_url="https://example.invalid",
            vita_voice_context_secret="fixture",
        ),
    )
    opened = []

    def respond(request):
        opened.append(request.url.path)
        return httpx.Response(
            302 if case == "redirect" else 200,
            headers={"content-type": "audio/mpeg", "location": "https://other.invalid"},
            content=b"test",
        )

    constructor = httpx.AsyncClient
    monkeypatch.setattr(
        audio.httpx,
        "AsyncClient",
        lambda **kw: constructor(transport=httpx.MockTransport(respond), **kw),
    )
    if case == "oversize":
        monkeypatch.setattr(audio, "MAX_AUDIO", 3)
    sink = AsyncMock()
    monkeypatch.setattr(audio.evidence, "store", sink)
    await audio.archive_verified_audio(record)
    assert len(opened) == int(case in ("closed", "redirect", "oversize"))
    if case == "closed":
        assert sink.await_args.args[-1] == start
        assert sink.await_args.args[1] == "audio"
    else:
        sink.assert_not_awaited()
