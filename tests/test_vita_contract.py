"""Contrato HTTP BACK v1 ejecutado con transporte simulado, sin pacientes reales."""

import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

from app.core.config import get_settings
from app.graph.graph import build_graph
from app.tools.registry import TOOLS_BY_NAME
from app.vita.client import read_context
from app.vita.routing import capability_scope
from tests.fakes import FakeToolAwareModel, RecordingFakeModel

REAL_CLIENT = httpx.AsyncClient


@pytest.fixture
def backend(monkeypatch):
    requests = []
    settings = get_settings()
    monkeypatch.setattr(settings, "backend_base_url", "https://backend.test")

    def install(body, status=200):
        async def handle(request):
            requests.append(request)
            assert request.headers["x-internal-key"] == settings.internal_api_key
            return httpx.Response(status, json=body)

        monkeypatch.setattr(
            "app.vita.client.httpx.AsyncClient",
            lambda **kwargs: REAL_CLIENT(
                **kwargs,
                transport=httpx.MockTransport(handle),
            ),
        )

    return install, requests


def envelope(**overrides):
    return {
        "status": "ok",
        "asOf": "2026-11-14T14:00:00Z",
        "localDate": "2026-11-14",
        "resourceVersion": "rev-a",
        "data": {"rest": True},
        "actions": [
            {
                "type": "navigate",
                "destination": "exercise",
                "resourceId": None,
                "localDate": "2026-11-14",
                "resourceVersion": "rev-a",
            }
        ],
        "sources": [{"capability": "exercise", "caseUse": "GetSnapshotQuery"}],
        **overrides,
    }


@pytest.mark.parametrize(
    "scope", ["day", "nutrition", "assessments", "podcast", "exercise", "progress"]
)
async def test_six_tools_use_only_authenticated_identity_and_export_actions(scope, backend):
    install, requests = backend
    install(envelope())
    name = f"get_my_{scope}"
    graph = build_graph(
        model=FakeToolAwareModel(
            responses=[
                AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": "read"}]),
                AIMessage(content="Hoy corresponde descanso"),
            ]
        ),
        tools=[TOOLS_BY_NAME[name]],
        checkpointer=MemorySaver(),
    )
    result = await graph.ainvoke(
        {"input": "Lo de hoy"},
        config={"configurable": {"thread_id": f"a::{scope}", "user_id": "a"}},
    )
    assert len(requests) == 1
    assert requests[0].url.path == "/api/v1/internal/vita/context"
    assert dict(requests[0].url.params) == {"userId": "a", "scope": scope}
    assert result["app_actions"] == envelope()["actions"]
    assert result["data_sources"] == envelope()["sources"]
    assert result["tools_used"] == [name]


@pytest.mark.parametrize(
    "question", ["Vita, ¿qué me falta hoy?", "What\u2019s my next step today?"]
)
async def test_next_step_prepared_from_backend_before_generation(question, backend):
    install, requests = backend
    data = {"nextStep": {"kind": "log_weight", "basis": "pending_vitals_without_weight"}}
    payload = envelope(data=data, actions=[])
    install(payload)
    name = f"get_my_{capability_scope(question, unambiguous=True)}"
    assert name == "get_my_next_step"
    model = RecordingFakeModel(responses=[AIMessage(content="Want to log your weight?")])
    graph = build_graph(
        model=model,
        tools=[TOOLS_BY_NAME[name]],
        prepare_tools=[name],
        checkpointer=MemorySaver(),
    )
    result = await graph.ainvoke(
        {"input": question},
        config={"configurable": {"thread_id": "a::next", "user_id": "a", "vita_safety": True}},
    )
    assert len(requests) == 1
    assert dict(requests[0].url.params) == {"userId": "a", "scope": "next_step"}
    assert result["tools_used"] == [name]
    assert result["data_sources"] == payload["sources"]
    assert any("pending_vitals_without_weight" in str(m.content) for m in result["messages"])
    assert any(
        isinstance(m, SystemMessage) and "VITA NEXT STEP" in m.content
        for prompt in model.prompts
        for m in prompt
    )


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"nextStep": {"kind": "new_dose", "basis": "due_dose"}},
        {"nextStep": {"kind": "log_medication", "basis": "pending_task"}},
        {"nextStep": {"kind": "complete_assessment", "basis": "pending_task"}},
        {"nextStep": {"kind": "log_weight", "basis": "pending_vitals_without_weight", "value": 70}},
    ],
)
async def test_invalid_next_step_does_not_reach_prompt(data, backend):
    install, _ = backend
    install(envelope(data=data))
    result = await read_context("next_step", "a")
    assert result.status == "unavailable"
    assert result.data is None
    assert result.actions == []


@pytest.mark.parametrize("question", ["Hola Vita", "How does a health assessment work?"])
def test_greetings_and_general_questions_do_not_request_next_step(question):
    assert capability_scope(question) != "next_step"


@pytest.mark.parametrize("args", [{"user_id": "other"}, {"userId": "other"}, {"date": "tomorrow"}])
async def test_model_cannot_choose_identity_or_date(args, backend):
    install, requests = backend
    install(envelope())
    graph = build_graph(
        model=FakeToolAwareModel(
            responses=[
                AIMessage(
                    content="", tool_calls=[{"name": "get_my_day", "args": args, "id": "foreign"}]
                ),
                AIMessage(content="No autorizado"),
            ]
        ),
        tools=[TOOLS_BY_NAME["get_my_day"]],
        checkpointer=MemorySaver(),
    )
    await graph.ainvoke(
        {"input": "Otro paciente"},
        config={
            "configurable": {"thread_id": "a::only", "user_id": "a"},
        },
    )
    assert requests == []


@pytest.mark.parametrize("status", ["empty", "unavailable", "forbidden", "stale"])
async def test_backend_states_are_preserved_and_cannot_offer_actions(status, backend):
    install, _ = backend
    install(
        envelope(status=status),
        {"empty": 200, "unavailable": 503, "forbidden": 403, "stale": 409}[status],
    )
    result = await read_context("nutrition", "a")
    assert result.status == status
    assert result.actions == []


@pytest.mark.parametrize(
    "code,expected", [(403, "forbidden"), (404, "unavailable"), (500, "unavailable")]
)
async def test_http_failures_are_not_misrepresented_as_no_plan(code, expected, backend):
    install, _ = backend
    install(envelope(status="forbidden") if code == 403 else {}, code)
    assert (await read_context("nutrition", "a")).status == expected


@pytest.mark.parametrize("code,status", [(200, "stale"), (409, "ok"), (503, "ok"), (403, "ok")])
async def test_incoherent_http_envelope_cannot_supply_facts_or_actions(code, status, backend):
    install, _ = backend
    install(envelope(status=status), code)
    result = await read_context("day", "a")
    assert result.status == "unavailable"
    assert result.data is None and result.actions == [] and result.sources == []


async def test_valid_stale_409_is_preserved_without_previous_data(backend):
    install, _ = backend
    install(envelope(status="stale", data={"prior": "must not be used"}), 409)
    result = await read_context("exercise", "a")
    assert result.status == "stale" and result.resource_version == "rev-a"
    assert result.data is None and result.actions == [] and result.sources == []


@pytest.mark.parametrize("code", [403, 409, 503])
async def test_arbitrary_error_body_is_not_a_capability_envelope(code, backend):
    install, _ = backend
    install({"status": code, "title": "ProblemDetails", "data": {"secret": "not facts"}}, code)
    result = await read_context("day", "a")
    assert result.status == "unavailable"
    assert result.data is None and result.actions == []


async def test_empty_200_preserves_pending_review_without_draft_or_action(backend):
    install, _ = backend
    install(envelope(status="empty", data={"availability": "pending_review"}), 200)
    result = await read_context("nutrition", "a")
    assert result.status == "empty"
    assert result.data == {"availability": "pending_review"} and result.actions == []


async def test_arbitrary_navigation_url_is_rejected(backend):
    install, _ = backend
    install(envelope(actions=[{"type": "navigate", "destination": "https://evil.test"}]))
    assert (await read_context("day", "a")).status == "unavailable"


async def test_missing_identity_never_calls_backend(backend):
    install, requests = backend
    install(envelope())
    result = await read_context("day", "")
    assert result.status == "unavailable"
    assert not requests


async def test_http_timeout_and_cancellation_release_upstream(monkeypatch):
    started, cancelled = asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(get_settings(), "backend_base_url", "https://backend.test")
    monkeypatch.setattr(get_settings(), "vita_http_timeout", 0.02)

    async def slow(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(
        "app.vita.client.httpx.AsyncClient",
        lambda **kwargs: REAL_CLIENT(
            **kwargs,
            transport=httpx.MockTransport(slow),
        ),
    )
    assert (await read_context("day", "a")).status == "unavailable"
    assert started.is_set() and cancelled.is_set()


async def test_response_size_is_bounded(backend):
    install, _ = backend
    install(envelope(data={"oversized": "x" * 65000}))
    assert (await read_context("day", "a")).status == "unavailable"


@pytest.mark.parametrize(
    "scope,field",
    [
        ("day", "week"),
        ("nutrition", "meals"),
        ("exercise", "exercise"),
        ("progress", "rewards"),
    ],
)
def test_motor_context_preserves_projection(backend, monkeypatch, scope, field):
    from app.tools import vita

    install, requests = backend
    data = {"day": 40, field: [{"grams": 75, "code": "test"}]}
    install(envelope(data=data, actions=[]))
    monkeypatch.setattr(vita, "get_config", lambda: {"configurable": {"user_id": "u1"}})
    import json

    result = asyncio.run(getattr(vita, f"get_my_{scope}").ainvoke({}))
    assert json.loads(result)["data"] == data
    assert requests[0].url.params["scope"] == scope


def test_current_motor_menu_does_not_require_legacy_prescription():
    from app.vita.client import _read_result
    from app.vita.contracts import NutritionRecord

    record = NutritionRecord.model_validate(
        {
            "date": "2026-12-12",
            "plan": None,
            "history": [],
            "recommendations": [],
            "motor365": {
                "day": 40,
                "todayLocalDate": "2026-12-12",
                "nutrition": {"kcal": 2000},
                "meals": [{"options": [{"grams": 75}]}],
            },
        }
    )
    result = _read_result(record)
    assert result.status == "ok" and result.message is None
    assert "grams" in result.to_tool_json()


@pytest.mark.parametrize(
    "question",
    [
        "Hola, Vita Sirven. Grandes de estar, por donde empiezo.",
        "Hola, Vita. ¿Por dónde empiezo hoy?",
        "¿Por dónde empiezo?",
        "Where should I start?",
    ],
)
async def test_spoken_start_uses_verified_step(question, backend):
    install, requests = backend
    install(
        envelope(
            data={"nextStep": {"kind": "complete_checkin", "basis": "pending_motor_checkin"}},
            actions=[],
        )
    )
    name = f"get_my_{capability_scope(question, unambiguous=True)}"
    assert name == "get_my_next_step"
    model = RecordingFakeModel(responses=[AIMessage(content="Hey, I'm Vita.")])
    graph = build_graph(
        model=model, tools=[TOOLS_BY_NAME[name]], prepare_tools=[name], checkpointer=MemorySaver()
    )
    result = await graph.ainvoke(
        {"input": question},
        config={
            "configurable": {
                "thread_id": "a::voice",
                "user_id": "a",
                "vita_safety": True,
                "message_channel": "voice",
                "language": "es",
            }
        },
    )
    assert len(requests) == 1
    assert not model.prompts
    assert ("check in" if question.startswith("Where") else "cerrar el día") in result["messages"][
        -1
    ].content


@pytest.mark.parametrize(
    "question, language",
    [
        (
            "¿Qué tengo en el menú del desayuno de hoy? "
            "Dime los alimentos y las porciones en gramos.",
            "es",
        ),
        ("What are my breakfast foods and portions in grams today?", "en"),
    ],
)
async def test_spoken_breakfast_portions(question, language, backend):
    from tests.test_motor_delivery import PORTIONS

    install, requests = backend
    meals = [dict(PORTIONS["meals"][0], id="breakfast")]
    install(
        envelope(
            data={"meals": meals},
            actions=[],
            sources=[{"capability": "nutrition", "caseUse": "Motor365"}],
        )
    )
    name = f"get_my_{capability_scope(question, unambiguous=True)}"
    assert name == "get_my_nutrition"
    draft = (
        "Hey, I'm Vita. Your breakfast includes Greek yogurt (175 g) and whole wheat bread (70 g)."
        if language == "en"
        else "¡Hola! Para desayunar tienes yogur griego natural (175 g) y pan integral (70 g)."
    )
    model = RecordingFakeModel(responses=[AIMessage(content=draft)])
    graph = build_graph(
        model=model, tools=[TOOLS_BY_NAME[name]], prepare_tools=[name], checkpointer=MemorySaver()
    )
    result = await graph.ainvoke(
        {"input": question},
        config={
            "configurable": {
                "thread_id": "a::voice",
                "user_id": "a",
                "vita_safety": True,
                "message_channel": "voice",
                "language": language,
            }
        },
    )
    assert len(requests) == 1
    assert len(model.prompts) == 1
    spoken = result["messages"][-1].content
    assert "175 g" in spoken and "70 g" in spoken
    assert ("Greek yogurt" if language == "en" else "yogur griego natural") in spoken
    assert "Hola" not in spoken and "Hey" not in spoken
