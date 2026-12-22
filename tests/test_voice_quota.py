"""Límite mensual de minutos de voz: la cuenta, el rechazo y la política de fallo."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core.config import get_settings
from app.voice import client as voice_client
from app.voice import usage
from app.voice.store import VoiceContextError
from app.voice.usage import CALL_CAP_SECONDS, UsageRow

NOW = datetime(2026, 12, 22, 20, 0, tzinfo=UTC)


def row(minutes_ago, duration=None, rid="s1"):
    return UsageRow(rid, f"conv_{rid}", NOW - timedelta(minutes=minutes_ago), duration)


def settings(limit=300):
    return SimpleNamespace(
        vita_voice_monthly_limit_seconds=limit,
        elevenlabs_base_url="https://api.elevenlabs.test",
        elevenlabs_api_key="sk_test_no_real",
        elevenlabs_timeout=5,
    )


def test_month_starts_on_the_first_in_utc():
    assert usage.month_start(NOW) == datetime(2026, 12, 1, tzinfo=UTC)
    assert usage.month_start(datetime(2027, 1, 1, 0, 0, tzinfo=UTC)) == datetime(
        2027, 1, 1, tzinfo=UTC
    )


def test_reconciled_calls_count_their_real_duration():
    assert usage.used_seconds([row(60, 95, "a"), row(90, 40, "b")], NOW) == 135


def test_a_recent_unreconciled_call_counts_elapsed_time_up_to_one_call():
    assert usage.used_seconds([row(2, None)], NOW) == 120
    assert usage.used_seconds([row(25, None)], NOW) == CALL_CAP_SECONDS


def test_remaining_never_goes_below_zero():
    assert usage.remaining_seconds(300, 120) == 180
    assert usage.remaining_seconds(300, 900) == 0


@pytest.mark.asyncio
async def test_no_limit_means_no_query_and_no_remaining(monkeypatch):
    async def boom(*_):
        raise AssertionError("must not read usage when the limit is off")

    monkeypatch.setattr(usage, "_month_rows", boom)
    assert await usage.check_voice_quota(settings(0), "u1") is None


@pytest.mark.asyncio
async def test_returns_what_is_left(monkeypatch):
    async def rows(*_):
        return [row(120, 100)]

    async def same(_s, rs, _n):
        return rs

    monkeypatch.setattr(usage, "_month_rows", rows)
    monkeypatch.setattr(usage, "_reconcile", same)
    assert await usage.check_voice_quota(settings(300), "u1") == 200


@pytest.mark.asyncio
async def test_rejects_with_429_once_the_month_is_used_up(monkeypatch):
    async def rows(*_):
        return [row(120, 290)]

    async def same(_s, rs, _n):
        return rs

    monkeypatch.setattr(usage, "_month_rows", rows)
    monkeypatch.setattr(usage, "_reconcile", same)
    with pytest.raises(VoiceContextError) as caught:
        await usage.check_voice_quota(settings(300), "u1")
    assert caught.value.status == 429
    assert str(caught.value) == "voice_quota_exceeded"


@pytest.mark.asyncio
async def test_a_failure_of_our_own_never_blocks_the_patient(monkeypatch):
    async def broken(*_):
        raise RuntimeError("database down")

    monkeypatch.setattr(usage, "_month_rows", broken)
    assert await usage.check_voice_quota(settings(300), "u1") is None


@pytest.mark.asyncio
async def test_reconcile_stores_provider_durations_only_for_finished_calls(monkeypatch):
    asked = []

    async def duration(_settings, conversation_id):
        asked.append(conversation_id)
        return 77

    saved = {}

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def execute(self, statement):
            saved["sql"] = str(statement)

        async def commit(self):
            saved["committed"] = True

    monkeypatch.setattr(usage, "get_call_duration", duration)
    monkeypatch.setattr(usage, "async_session", lambda: FakeSession())
    rows = [row(120, None, "old"), row(2, None, "new"), row(300, 50, "done")]
    result = await usage._reconcile(settings(), rows, NOW)
    assert asked == ["conv_old"]
    assert {r.id: r.duration_seconds for r in result} == {"old": 77, "new": None, "done": 50}
    assert saved["committed"]
    assert "duration_seconds IS NULL" in saved["sql"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response,expected",
    [
        (httpx.Response(200, json={"metadata": {"call_duration_secs": 42}}), 42),
        (httpx.Response(200, json={"metadata": {"call_duration_secs": 12.7}}), 12),
        (httpx.Response(404), 0),
        (httpx.Response(500), None),
        (httpx.Response(401), None),
        (httpx.Response(200, json={"metadata": {}}), None),
        (httpx.Response(200, json={"metadata": {"call_duration_secs": -5}}), None),
        (httpx.Response(200, json={"metadata": {"call_duration_secs": True}}), None),
        (httpx.Response(200, content=b"not json"), None),
    ],
)
async def test_call_duration_from_the_provider(monkeypatch, response, expected):
    def handler(request):
        assert request.url.path == "/v1/convai/conversations/conv_ok"
        assert request.headers["xi-api-key"] == "sk_test_no_real"
        return response

    transport = httpx.MockTransport(handler)

    class Patched(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("transport", transport)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(voice_client.httpx, "AsyncClient", Patched)
    assert await voice_client.get_call_duration(settings(), "conv_ok") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["", "a/b", "../x", "c?x=1", "x" * 200])
async def test_call_duration_rejects_odd_ids_without_calling_out(monkeypatch, bad):
    monkeypatch.setattr(
        voice_client.httpx,
        "AsyncClient",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")),
    )
    assert await voice_client.get_call_duration(settings(), bad) is None


@pytest.fixture
def route_env(monkeypatch):
    monkeypatch.setenv("AUTO_MIGRATE", "false")
    monkeypatch.setenv("VOICE_ENABLED", "true")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_the_session_route_answers_429_without_touching_the_provider(monkeypatch, route_env):
    async def exhausted(*_):
        raise VoiceContextError("voice_quota_exceeded", 429, metadata={"remaining_seconds": 0})

    monkeypatch.setattr("app.api.routes.voice.check_voice_quota", exhausted)
    monkeypatch.setattr(
        "app.api.routes.voice.create_signed_url",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call ElevenLabs")),
    )
    headers = {"X-Internal-Key": get_settings().internal_api_key}
    with TestClient(create_app()) as client:
        response = client.post(
            "/internal/voice/session",
            json={"user_id": "u-test", "language": "es", "supports_vita_voice": True},
            headers=headers,
        )
    assert response.status_code == 429
    assert response.json()["detail"] == "voice_quota_exceeded"


def test_clients_without_vita_voice_are_not_measured(monkeypatch, route_env):
    async def boom(*_):
        raise AssertionError("legacy clients have no session record to count")

    monkeypatch.setattr("app.api.routes.voice.check_voice_quota", boom)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "")
    get_settings.cache_clear()
    headers = {"X-Internal-Key": get_settings().internal_api_key}
    with TestClient(create_app()) as client:
        response = client.post(
            "/internal/voice/session",
            json={"user_id": "u-test", "language": "es"},
            headers=headers,
        )
    assert response.status_code == 503  # incomplete provider config, not a quota answer
