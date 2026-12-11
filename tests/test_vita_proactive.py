"""Vita proactiva (corte 1): catálogo de plantillas y `POST /internal/agents/proactive/deliver`.

Verifica que:
1. Toda variante del catálogo (es/en, T1-T5) pasa `classify_output` con cualquier
   combinación válida de variables.
2. La variante se elige de forma determinista por `event_id`.
3. El endpoint exige clave interna (401), respeta el kill switch (503), valida el
   cuerpo con `extra="forbid"` (422), bloquea renders que no pasan la guarda,
   es idempotente por `event_id` (`duplicate`), aísla por usuario y nunca llama al LLM.
"""

from __future__ import annotations

import itertools
from typing import get_args
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.api.deps import get_db_session, get_graph
from app.api.main import create_app
from app.api.routes.proactive import VITA_PROACTIVE_KEY, proactive_message_id
from app.core.config import get_settings
from app.graph.graph import build_graph
from app.safety.vita_delivery import classify_output
from app.vita import proactive_templates
from app.vita.contracts import NextStep, NextStepKind
from app.vita.proactive_templates import (
    CATALOG,
    LANGUAGES,
    NEXT_STEP_PHRASES,
    TEMPLATE_VERSION,
    TRIGGERS,
    ProactiveVariablesInput,
    render_proactive,
    select_template,
)
from tests.fakes import FakeToolAwareModel

URL = "/internal/agents/proactive/deliver"
HEADERS = {"X-Internal-Key": get_settings().internal_api_key}
NEXT_STEP_KINDS: tuple[NextStepKind, ...] = get_args(NextStepKind)

# --- Catálogo ---------------------------------------------------------------


def _variant_cases():
    """Cada variante con cada combinación de valores de los marcadores que usa."""
    for (_trigger, language), templates in CATALOG.items():
        unit = ("día", "días") if language == "es" else ("day", "days")
        options = {
            "name": ["", " Ana", " María José"],
            "name_comma": ["", ", Ana", ", María José"],
            "next_step": [p for p in NEXT_STEP_PHRASES[language].values() if p],
            "since": [f"1 {unit[0]}", f"365 {unit[1]}"],
            "streak": [f"1 {unit[0]}", f"999 {unit[1]}"],
        }
        for template in templates:
            keys = sorted(template.placeholders)
            for combo in itertools.product(*(options[k] for k in keys)):
                values = dict(zip(keys, combo, strict=True))
                yield pytest.param(
                    template.text.format(**values),
                    id=f"{template.variant_id}-{'-'.join(c.strip() or 'anon' for c in combo)}",
                )


def test_catalog_has_two_or_three_variants_per_trigger_and_language():
    assert set(CATALOG) == set(itertools.product(TRIGGERS, LANGUAGES))
    for templates in CATALOG.values():
        assert 2 <= len(templates) <= 3
    ids = [t.variant_id for templates in CATALOG.values() for t in templates]
    assert len(ids) == len(set(ids))
    assert TEMPLATE_VERSION


@pytest.mark.parametrize("text", list(_variant_cases()))
def test_every_variant_passes_classify_output(text):
    assert classify_output(text) is None, text


@pytest.mark.parametrize(("language", "kind"), list(itertools.product(LANGUAGES, NEXT_STEP_KINDS)))
def test_next_step_phrases_cover_contract_and_pass_guard(language, kind):
    assert set(NEXT_STEP_PHRASES[language]) == set(
        get_args(NextStep.model_fields["kind"].annotation)
    )
    phrase = NEXT_STEP_PHRASES[language][kind]
    assert phrase is None or classify_output(phrase) is None


@pytest.mark.parametrize(("trigger", "language"), list(itertools.product(TRIGGERS, LANGUAGES)))
def test_render_is_deterministic_and_covers_variants(trigger, language):
    variables = ProactiveVariablesInput(first_name="Ana", streak_days=6, days_since=9)
    event = uuid4()
    first = render_proactive(trigger, language, event, variables)
    assert first.approved
    assert render_proactive(trigger, language, event, variables) == first

    available = frozenset({"streak", "since"})
    expected = {
        t.variant_id
        for t in CATALOG[(trigger, language)]
        if t.requires <= available
        and len(t.requires)
        == max(len(c.requires) for c in CATALOG[(trigger, language)] if c.requires <= available)
    }
    seen = set()
    for i in range(12):
        template = select_template(trigger, language, UUID(int=i), available)
        assert template is not None
        seen.add(template.variant_id)
    assert seen == expected


def test_streak_risk_without_streak_is_blocked_for_missing_variables():
    rendered = render_proactive("streak_risk", "es", uuid4(), ProactiveVariablesInput())
    assert rendered.text is None
    assert rendered.reason == "missing_variables"


def test_measure_due_without_days_uses_generic_variant():
    rendered = render_proactive("measure_due", "en", uuid4(), ProactiveVariablesInput())
    assert rendered.approved
    assert rendered.variant_id == "measure_due.en.3"


def test_checkin_wrap_with_medication_step_only_thanks():
    rendered = render_proactive(
        "checkin_wrap", "es", uuid4(), ProactiveVariablesInput(next_step_kind="log_medication")
    )
    assert rendered.approved
    assert rendered.variant_id == "checkin_wrap.es.3"


def test_checkin_wrap_suggests_authorized_next_step():
    rendered = render_proactive(
        "checkin_wrap", "en", uuid4(), ProactiveVariablesInput(next_step_kind="log_meal")
    )
    assert rendered.text is not None
    assert "log today's meal" in rendered.text


def test_render_blocked_when_guard_flags_text(monkeypatch):
    monkeypatch.setattr(proactive_templates, "classify_output", lambda _text: "clinical_output")
    rendered = render_proactive("plan_idle", "es", uuid4(), ProactiveVariablesInput())
    assert rendered.text is None
    assert rendered.reason == "clinical_output"
    assert not rendered.approved


# --- Endpoint -----------------------------------------------------------------


class FakeDbSession:
    """Sesión de BD fake: los tests de API no tocan Postgres."""

    async def add(self, *args, **kwargs):
        pass

    async def commit(self):
        pass

    async def rollback(self):
        pass

    async def get(self, *args, **kwargs):
        return None

    async def execute(self, *args, **kwargs):
        return None


@pytest.fixture
def graph():
    """Grafo con LLM falso SIN respuestas: si se invoca, falla ruidosamente."""
    return build_graph(model=FakeToolAwareModel(responses=[]), checkpointer=MemorySaver())


@pytest.fixture
def client(graph):
    app = create_app()
    app.dependency_overrides[get_graph] = lambda: graph
    app.dependency_overrides[get_db_session] = FakeDbSession
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(get_settings(), "vita_proactive_enabled", True)


def _payload(**overrides):
    body = {
        "event_id": str(uuid4()),
        "user_id": "user-1",
        "trigger": "streak_risk",
        "language": "es",
        "variables": {"first_name": "Ana", "streak_days": 6},
        "reason_code": "streak_open_today",
    }
    body.update(overrides)
    return body


async def _messages(graph, user_id: str) -> list:
    thread = f"proactive-{user_id}"
    state = await graph.aget_state({"configurable": {"thread_id": f"{user_id}::{thread}"}})
    return (state.values or {}).get("messages", [])


def test_flag_defaults_to_false():
    assert type(get_settings()).model_fields["vita_proactive_enabled"].default is False


def test_requires_internal_key(client, enabled):
    assert client.post(URL, json=_payload()).status_code == 401
    assert client.post(URL, json=_payload(), headers={"X-Internal-Key": "x"}).status_code == 401


def test_returns_503_when_flag_off(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "vita_proactive_enabled", False)
    res = client.post(URL, json=_payload(), headers=HEADERS)
    assert res.status_code == 503


@pytest.mark.parametrize(
    "overrides",
    [
        {"unexpected": "x"},
        {"event_id": "no-uuid"},
        {"trigger": "vital_out_of_range"},
        {"language": "fr"},
        {"user_id": ""},
        {"reason_code": "Contiene espacios"},
        {"variables": {"streak_days": 0}},
        {"variables": {"streak_days": "6"}},
        {"variables": {"days_since": 366}},
        {"variables": {"first_name": "Ana; toma 500 mg"}},
        {"variables": {"first_name": "x" * 41}},
        {"variables": {"next_step_kind": "take_pill"}},
        {"variables": {"weight_kg": 80}},
    ],
)
def test_invalid_payload_returns_422(client, enabled, overrides):
    res = client.post(URL, json=_payload(**overrides), headers=HEADERS)
    assert res.status_code == 422


async def test_sent_injects_message_with_metadata_without_llm(client, enabled, graph):
    body = _payload()
    res = client.post(URL, json=body, headers=HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["decision"] == "sent"
    assert data["message_id"] == proactive_message_id(UUID(body["event_id"]))
    assert "6 días" in data["text"]
    assert data["template_version"] == TEMPLATE_VERSION

    messages = await _messages(graph, "user-1")
    assert len(messages) == 1
    message = messages[0]
    assert isinstance(message, AIMessage)
    assert message.id == data["message_id"]
    assert message.content == data["text"]
    meta = message.additional_kwargs[VITA_PROACTIVE_KEY]
    assert meta == {
        "event_id": body["event_id"],
        "trigger": "streak_risk",
        "topic": "streak_risk",
        "reason_code": "streak_open_today",
        "language": "es",
        "template_version": TEMPLATE_VERSION,
        "variant_id": meta["variant_id"],
    }
    assert meta["variant_id"].startswith("streak_risk.es.")


async def test_resend_returns_duplicate_without_reinjecting(client, enabled, graph):
    body = _payload()
    first = client.post(URL, json=body, headers=HEADERS).json()
    second = client.post(URL, json=body, headers=HEADERS)
    assert second.status_code == 200
    dup = second.json()
    assert dup["decision"] == "duplicate"
    assert dup["message_id"] == first["message_id"]
    assert dup["text"] == first["text"]
    assert len(await _messages(graph, "user-1")) == 1


async def test_blocked_when_render_fails_guard(client, enabled, graph, monkeypatch):
    monkeypatch.setattr(proactive_templates, "classify_output", lambda _text: "clinical_output")
    res = client.post(URL, json=_payload(), headers=HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["decision"] == "blocked"
    assert data["reason"] == "clinical_output"
    assert data["text"] is None
    assert data["message_id"] is None
    assert await _messages(graph, "user-1") == []


async def test_blocked_when_required_variable_missing(client, enabled, graph):
    res = client.post(URL, json=_payload(variables={}), headers=HEADERS)
    assert res.json() == {
        "decision": "blocked",
        "message_id": None,
        "text": None,
        "reason": "missing_variables",
        "template_version": TEMPLATE_VERSION,
    }
    assert await _messages(graph, "user-1") == []


async def test_threads_are_isolated_per_user(client, enabled, graph):
    event = str(uuid4())
    a = client.post(URL, json=_payload(event_id=event, user_id="user-a"), headers=HEADERS)
    b = client.post(
        URL,
        json=_payload(
            event_id=event,
            user_id="user-b",
            trigger="plan_idle",
            variables={"first_name": "Luz"},
        ),
        headers=HEADERS,
    )
    assert a.json()["decision"] == "sent"
    assert b.json()["decision"] == "sent"
    messages_a = await _messages(graph, "user-a")
    messages_b = await _messages(graph, "user-b")
    assert [m.content for m in messages_a] == [a.json()["text"]]
    assert [m.content for m in messages_b] == [b.json()["text"]]
    assert "Luz" not in messages_a[0].content
    assert "Ana" not in messages_b[0].content
