"""Captura confirmada de Vita (KAN-70): propuesta → confirmación explícita → recibo idempotente.

Trayecto real modelo (fake) → grafo → nodo de tools → cliente HTTP con transporte simulado
del backend. Sin API keys ni red.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from functools import partial

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agents.runtime_config import AgentRuntimeConfig
from app.agents.runtime_registry import AgentRuntimeRegistry
from app.core.config import get_settings
from app.graph.graph import build_graph
from app.tools.catalog import PROVIDER_CONVERTERS
from app.tools.policy import spec_for
from app.tools.registry import TOOLS_BY_NAME
from app.vita import client
from app.vita.capture import (
    CAPTURE_PROPOSE_TOOLS,
    PENDING_ARTIFACT,
    VITA_CAPTURE_TOOL_NAMES,
    capture_turn_id,
    explicit_confirmation,
    has_pending_proposals,
    previous_turn_proposals,
)
from app.vita.routing import capture_query
from tests.fakes import RecordingFakeModel

KEY = "capture-internal-key"
OWNER = "04b9df0a-b4bd-4779-89e6-72d05e001223"
WAMID = "wamid.HBgMNTczMDAwMDAwMDAwFQIAERgSQ0FQVFVSRVRFU1QA"
TOKEN = "cifrado-aes-gcm-sintetico"
WEIGHT = {"metric_code": "weight", "value": 80.5, "unit_code": "kg"}


def _expires(minutes: int = 5) -> str:
    return (datetime.now(UTC) + timedelta(minutes=minutes)).isoformat()


@pytest.fixture
def backend(monkeypatch):
    """BACK simulado: registra cada request y responde con el handler del test."""
    settings = get_settings()
    monkeypatch.setattr(settings, "backend_base_url", "http://backend.invalid")
    monkeypatch.setattr(settings, "internal_api_key", KEY)
    original = httpx.AsyncClient
    requests: list[httpx.Request] = []
    state = {"unusual": False, "confirm": None, "propose": None, "reminder": None}

    async def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/medications/reminder"):
            assert request.method == "GET" and request.url.params["userId"] == OWNER
            return httpx.Response(200, json=state["reminder"])
        requests.append(request)
        body = json.loads(request.content)
        if request.url.path.endswith("/capture/propose"):
            if state["propose"] is not None:
                return await state["propose"](request)
            return httpx.Response(
                200,
                json={
                    "token": TOKEN,
                    "expiresAt": _expires(),
                    "requiresAdditionalConfirmation": state["unusual"],
                    "data": {"tool": body["tool"], "metricCode": body.get("metricCode")},
                },
            )
        if state["confirm"] is not None:
            return await state["confirm"](request)
        return httpx.Response(
            200,
            json={
                "receiptId": "5c2b1f1e-0000-4000-8000-000000000001",
                "entityType": "clinical_measurement",
                "entityId": "5c2b1f1e-0000-4000-8000-000000000002",
            },
        )

    transport = httpx.MockTransport(route)
    monkeypatch.setattr(client.httpx, "AsyncClient", partial(original, transport=transport))
    return requests, state


def bodies(requests, action):
    return [json.loads(r.content) for r in requests if r.url.path.endswith(f"/capture/{action}")]


def call(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def capture_graph(*responses):
    model = RecordingFakeModel(responses=list(responses))
    graph = build_graph(
        model=model,
        tools=[TOOLS_BY_NAME[name] for name in sorted(VITA_CAPTURE_TOOL_NAMES)],
        checkpointer=MemorySaver(),
    )
    return graph, model


def config(channel="whatsapp", *, execution="exec-1", user: str | None = OWNER, **extra):
    configurable = {
        "thread_id": f"{OWNER}::capture-{channel}",
        "user_id": user,
        "message_channel": channel,
        "execution_id": execution,
        **extra,
    }
    if channel == "whatsapp":
        configurable.setdefault("channel_message_id", WAMID)
    return {"configurable": configurable}


def tool_results(state, name):
    return [
        json.loads(m.content)
        for m in state["messages"][state.get("turn_start_index", 0) :]
        if isinstance(m, ToolMessage) and m.name == name
    ]


# --- Política y contrato --------------------------------------------------------------


def test_captura_tiene_la_misma_politica_en_los_tres_canales():
    for name in VITA_CAPTURE_TOOL_NAMES:
        assert all(spec_for(name).allows(c) for c in ("text", "voice", "whatsapp"))
        assert spec_for(name).retries == 0
    confirm = spec_for("confirm_capture")
    assert confirm.max_calls_per_turn == 1 and not confirm.idempotent
    assert spec_for("record_measurement").max_calls_per_turn == 2  # sistólica + diastólica


@pytest.mark.parametrize("provider", PROVIDER_CONVERTERS)
@pytest.mark.parametrize("name", sorted(VITA_CAPTURE_TOOL_NAMES))
def test_esquemas_convertibles_sin_identidad_ni_estado(name, provider):
    schema = json.dumps(PROVIDER_CONVERTERS[provider](TOOLS_BY_NAME[name]))
    for forbidden in (
        "user_id",
        "userId",
        "patient_id",
        "patientId",
        "turn_id",
        "channel",
        "state",
    ):
        assert f'"{forbidden}"' not in schema


def test_turn_id_es_estable_distinto_por_contenido_y_acotado():
    first = capture_turn_id(
        WAMID, "record_measurement", {"metricCode": "systolic_bp", "value": 120}
    )
    again = capture_turn_id(
        WAMID, "record_measurement", {"value": 120, "metricCode": "systolic_bp"}
    )
    other = capture_turn_id(
        WAMID, "record_measurement", {"metricCode": "diastolic_bp", "value": 80}
    )
    assert first == again and first != other and first.startswith(f"{WAMID}:")
    long_id = capture_turn_id("w" * 400, "record_meal", {"meal": {"mealCode": "alm"}})
    assert len(long_id) <= 256 and long_id.startswith("sha256:")
    assert capture_turn_id("a\nb", "record_meal", {}).startswith("sha256:")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Sí", True),
        ("sí, por favor", True),
        ("Yes please", True),
        ("Confirmo", True),
        ("ok, regístralo", True),
        ("De acuerdo.", True),
        ("no", False),
        ("Sí pero eran 82", False),
        ("sí, espera", False),
        ("mejor no", False),
        ("cuéntame sobre el sueño", False),
        ("", False),
        ("si " + "x" * 80, False),
    ],
)
def test_confirmacion_explicita_es_determinista(text, expected):
    assert explicit_confirmation(text) is expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Registra mi peso de 80 kg", True),
        ("Hoy pesé 79,5 kg", True),
        ("Mi presión es 120/80", True),
        ("Ya me tomé la pastilla de la mañana", True),
        ("I took my meds", True),
        ("Log my mood as 4", True),
        ("¿Cuál es mi peso?", False),
        ("¿Qué es la presión arterial?", False),
        ("¿Qué desayuno hoy?", False),
        ("Hola Vita", False),
    ],
)
def test_intencion_de_captura(text, expected):
    assert capture_query(text) is expected


def test_el_artifact_con_token_no_se_serializa_hacia_el_proveedor():
    import inspect

    from langchain_anthropic.chat_models import _format_messages
    from langchain_openai.chat_models.base import _convert_message_to_dict

    message = ToolMessage(
        content='{"status": "proposed"}',
        tool_call_id="p-1",
        name="record_measurement",
        artifact={"kind": PENDING_ARTIFACT, "proposals": [{"token": TOKEN}]},
    )
    # langchain-anthropic exige `model` en versiones nuevas; en las antiguas no existe.
    supports_model = "model" in inspect.signature(_format_messages).parameters
    formatted = (
        _format_messages([message], model="claude-sonnet-4-6")
        if supports_model
        else _format_messages([message])
    )
    assert TOKEN not in str(formatted)
    assert TOKEN not in str(_convert_message_to_dict(message))


# --- Flujo en dos fases ---------------------------------------------------------------


async def test_whatsapp_propone_con_identidad_del_turno_y_sin_exponer_el_token(backend):
    requests, _ = backend
    graph, model = capture_graph(
        call("record_measurement", WEIGHT, "p-1"), AIMessage(content="¿Confirmas 80,5 kg?")
    )
    state = await graph.ainvoke({"input": "Registra mi peso: 80,5 kg"}, config=config())
    [proposal] = tool_results(state, "record_measurement")
    assert proposal["status"] == "proposed" and proposal["saved"] is False
    # El token vive solo en el artifact: ni el contenido que lee el modelo ni el payload
    # que se enviaría al proveedor lo contienen.
    assert TOKEN not in json.dumps(proposal)
    assert all(TOKEN not in str(m.content) for prompt in model.prompts for m in prompt)
    [body] = bodies(requests, "propose")
    assert body["channel"] == "vita_whatsapp" and body["tool"] == "record_measurement"
    assert body["turnId"].startswith(f"{WAMID}:")
    assert (body["metricCode"], body["value"], body["unitCode"]) == ("weight", 80.5, "kg")
    assert "userId" not in body and all(r.url.params["userId"] == OWNER for r in requests)
    assert requests[0].headers["X-Internal-Key"] == KEY
    assert bodies(requests, "confirm") == []
    message = next(m for m in state["messages"] if isinstance(m, ToolMessage))
    assert message.artifact["kind"] == PENDING_ARTIFACT
    assert message.artifact["proposals"][0]["token"] == TOKEN


async def test_confirmar_en_el_mismo_turno_de_la_propuesta_no_escribe(backend):
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_measurement", WEIGHT, "p-1"),
        call("confirm_capture", {"confirmed": True}, "c-1"),
        AIMessage(content="Listo"),
    )
    state = await graph.ainvoke({"input": "Sí, registra 80,5 kg"}, config=config())
    [result] = tool_results(state, "confirm_capture")
    assert result["code"] == "vita_capture_no_pending_proposal" and result["saved"] is False
    assert bodies(requests, "confirm") == []


@pytest.mark.parametrize(
    "channel,extra,source",
    [
        ("text", {}, "vita_chat"),
        ("voice", {"voice_user_text": "sí"}, "vita_voice"),
        ("whatsapp", {}, "vita_whatsapp"),
    ],
)
async def test_confirmacion_del_paciente_en_el_turno_siguiente_escribe_una_vez(
    backend, channel, extra, source
):
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_measurement", WEIGHT, "p-1"),
        AIMessage(content="¿Confirmas 80,5 kg?"),
        call("confirm_capture", {"confirmed": True}, "c-1"),
        AIMessage(content="Guardado."),
    )
    # En voz cada frase del paciente tiene su propio ID (repetir el ID es una enmienda ASR).
    first = {"user_message_id": "voice:s1:3:user"} if channel == "voice" else {}
    second = {"user_message_id": "voice:s1:4:user"} if channel == "voice" else {}
    await graph.ainvoke(
        {"input": "Registra mi peso 80,5 kg"}, config=config(channel, **first, **extra)
    )
    state = await graph.ainvoke(
        {"input": "sí"}, config=config(channel, execution="exec-2", **second, **extra)
    )
    [result] = tool_results(state, "confirm_capture")
    assert result["status"] == "recorded" and result["saved"] is True
    [proposed], [confirmed] = bodies(requests, "propose"), bodies(requests, "confirm")
    assert proposed["channel"] == confirmed["channel"] == source
    # El recibo se ancla al turno de ORIGEN, no al turno de la confirmación.
    assert confirmed["turnId"] == proposed["turnId"]
    assert confirmed == {
        "token": TOKEN,
        "channel": source,
        "turnId": proposed["turnId"],
        "confirmed": True,
        "confirmedUnusual": False,
    }


@pytest.mark.parametrize("reply", ["Sí pero eran 82 kg", "cuéntame sobre el sueño"])
async def test_el_modelo_no_puede_sustituir_el_si_del_paciente(backend, reply):
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_measurement", WEIGHT, "p-1"),
        AIMessage(content="¿Confirmas?"),
        call("confirm_capture", {"confirmed": True}, "c-1"),
        AIMessage(content="Necesito un sí o no."),
    )
    await graph.ainvoke({"input": "Registra mi peso 80,5 kg"}, config=config())
    state = await graph.ainvoke({"input": reply}, config=config(execution="exec-2"))
    [result] = tool_results(state, "confirm_capture")
    assert result["code"] == "vita_capture_explicit_confirmation_required"
    assert bodies(requests, "confirm") == []


async def test_rechazo_descarta_sin_llamar_al_backend(backend):
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_checkin", {"mood_score": 4}, "p-1"),
        AIMessage(content="¿Confirmas ánimo 4?"),
        call("confirm_capture", {"confirmed": False}, "c-1"),
        AIMessage(content="No guardé nada."),
    )
    await graph.ainvoke({"input": "Registra mi ánimo en 4"}, config=config())
    state = await graph.ainvoke({"input": "no"}, config=config(execution="exec-2"))
    assert tool_results(state, "confirm_capture")[0]["status"] == "cancelled"
    assert bodies(requests, "confirm") == []
    assert not has_pending_proposals(state)


async def test_fallo_transitorio_conserva_la_propuesta_y_reintenta_con_el_mismo_turn_id(backend):
    requests, state_backend = backend

    async def timeout(_):
        raise httpx.ReadTimeout("simulado")

    state_backend["confirm"] = timeout
    graph, _ = capture_graph(
        call("record_measurement", WEIGHT, "p-1"),
        AIMessage(content="¿Confirmas?"),
        call("confirm_capture", {"confirmed": True}, "c-1"),
        AIMessage(content="No pude guardarlo, ¿reintento?"),
        call("confirm_capture", {"confirmed": True}, "c-2"),
        AIMessage(content="Guardado."),
    )
    await graph.ainvoke({"input": "Registra mi peso 80,5 kg"}, config=config())
    failed = await graph.ainvoke({"input": "sí"}, config=config(execution="exec-2"))
    assert tool_results(failed, "confirm_capture")[0]["saved"] is False
    assert has_pending_proposals(failed)
    state_backend["confirm"] = None
    done = await graph.ainvoke({"input": "sí"}, config=config(execution="exec-3"))
    assert tool_results(done, "confirm_capture")[0]["status"] == "recorded"
    first, *rest = bodies(requests, "confirm")
    # Mismo token y turnId → BACK devuelve el mismo recibo
    assert rest and all(sent == first for sent in rest)


async def test_piloto_emite_plan_desde_modelo_sin_regex():
    from app.vita.pilot import pilot_steps

    graph, _ = capture_graph(
        call(
            "plan_ui_actions",
            {
                "steps": [
                    {"type": "navigate", "target": "prof"},
                    {"type": "navigate", "target": "home"},
                ]
            },
            "p-1",
        ),
        AIMessage(content="Un momento."),
    )
    state = await graph.ainvoke(
        {"input": "Quisiera echarle un vistazo a mi perfil y regresar al inicio"},
        config=config("text", pilot_required=True, vita_safety=True),
    )
    assert pilot_steps(state["messages"], [], "text") == [
        {"type": "navigate", "destination": "prof"},
        {"type": "navigate", "destination": "home"},
    ]


async def test_piloto_no_acepta_segunda_decision_inventada_por_modelo(backend):
    requests, state_backend = backend
    state_backend["unusual"] = True
    graph, _ = capture_graph(
        call("record_measurement", WEIGHT, "p-1"),
        AIMessage(content="¿Confirmas?"),
        call("confirm_capture", {"confirmed": True, "confirmed_unusual": True}, "c-1"),
        AIMessage(content="Confírmalo otra vez."),
        call("confirm_capture", {"confirmed": True}, "c-2"),
        AIMessage(content="Guardado."),
    )
    await graph.ainvoke(
        {"input": "Registra mi peso 80,5 kg"}, config=config("text", pilot_required=True)
    )
    for n in (2, 3):
        await graph.ainvoke(
            {"input": "sí"}, config=config("text", execution=f"exec-{n}", pilot_required=True)
        )
        assert len(bodies(requests, "confirm")) == n - 2
    assert bodies(requests, "confirm")[0]["confirmedUnusual"] is True


async def test_valor_inusual_exige_confirmacion_adicional(backend):
    requests, state_backend = backend
    state_backend["unusual"] = True
    graph, _ = capture_graph(
        call(
            "record_measurement",
            {"metric_code": "temperature_c", "value": 45, "unit_code": "celsius"},
            "p-1",
        ),
        AIMessage(content="Es un valor inusual, ¿lo confirmas?"),
        call("confirm_capture", {"confirmed": True}, "c-1"),
        AIMessage(content="Confírmalo otra vez."),
        call("confirm_capture", {"confirmed": True, "confirmed_unusual": True}, "c-2"),
        AIMessage(content="Guardado."),
    )
    await graph.ainvoke({"input": "Registra temperatura 45 grados"}, config=config())
    pending = await graph.ainvoke({"input": "sí"}, config=config(execution="exec-2"))
    assert (
        tool_results(pending, "confirm_capture")[0]["code"]
        == "vita_capture_additional_confirmation_required"
    )
    assert bodies(requests, "confirm") == []
    await graph.ainvoke({"input": "sí, confirmo"}, config=config(execution="exec-3"))
    [confirmed] = bodies(requests, "confirm")
    assert confirmed["confirmedUnusual"] is True


async def test_confirmar_por_otro_canal_no_escribe(backend):
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_measurement", WEIGHT, "p-1"),
        AIMessage(content="¿Confirmas?"),
        call("confirm_capture", {"confirmed": True}, "c-1"),
        AIMessage(content="No."),
    )
    await graph.ainvoke({"input": "Registra mi peso 80,5 kg"}, config=config("text"))
    state = await graph.ainvoke(
        {"input": "sí"},
        config={
            "configurable": {
                **config("text")["configurable"],
                "message_channel": "whatsapp",
                "channel_message_id": WAMID,
            }
        },
    )
    assert tool_results(state, "confirm_capture")[0]["code"] == "vita_capture_turn_mismatch"
    assert bodies(requests, "confirm") == []


async def test_sin_identidad_o_con_selector_de_paciente_no_llama_al_backend(backend):
    requests, _ = backend
    graph, _ = capture_graph(call("record_measurement", WEIGHT, "p-1"), AIMessage(content="x"))
    anonymous = await graph.ainvoke({"input": "Registra mi peso 80,5 kg"}, config=config(user=None))
    assert tool_results(anonymous, "record_measurement")[0]["code"] == "vita_identity_required"
    graph, _ = capture_graph(
        call("record_measurement", {**WEIGHT, "patient_id": OWNER}, "p-1"),
        AIMessage(content="x"),
    )
    injected = await graph.ainvoke({"input": "Registra mi peso 80,5 kg"}, config=config())
    assert tool_results(injected, "record_measurement")[0]["code"] == "tool_not_authorized"
    assert requests == []


async def test_error_de_validacion_del_backend_devuelve_solo_el_codigo(backend):
    _, state_backend = backend

    async def out_of_range(_):
        return httpx.Response(
            400,
            json={"title": "Bad Request", "errors": {"value": ["VITA_CAPTURE_VALUE_OUT_OF_RANGE"]}},
        )

    state_backend["propose"] = out_of_range
    graph, _ = capture_graph(
        call("record_measurement", {**WEIGHT, "value": 900}, "p-1"), AIMessage(content="x")
    )
    state = await graph.ainvoke({"input": "Registra mi peso 900 kg"}, config=config())
    [result] = tool_results(state, "record_measurement")
    assert result["code"] == "vita_capture_value_out_of_range" and result["saved"] is False


# --- Concesión de tools ---------------------------------------------------------------


async def test_config_erp_no_concede_captura_sin_el_overlay_vita():
    registry = AgentRuntimeRegistry(
        model_factory=lambda **_: RecordingFakeModel(responses=[AIMessage(content="ok")]),
        checkpointer_factory=MemorySaver,
    )
    names = ["calculate", "record_measurement", "confirm_capture"]
    assert [t.name for t in registry._select_tools(names, "erp")] == ["calculate"]
    granted = registry._select_tools(names, "erp", allow_capture=True)
    assert [t.name for t in granted] == names
    compiled = await registry._compile("erp", "v1", AgentRuntimeConfig(tools=names))
    overlay = await registry.with_vita_reads(compiled, allow_capture=True)
    assert set(overlay.runtime_config.tools) >= VITA_CAPTURE_TOOL_NAMES
    closed = await registry.with_vita_reads(compiled, allow_capture=False)
    assert not VITA_CAPTURE_TOOL_NAMES & set(closed.runtime_config.tools)


def test_solo_cuentan_propuestas_vigentes_del_turno_anterior():
    def proposal(turn, minutes=5):
        return ToolMessage(
            content="{}",
            tool_call_id=turn,
            name=CAPTURE_PROPOSE_TOOLS[0],
            artifact={
                "kind": PENDING_ARTIFACT,
                "proposals": [
                    {
                        "turn_id": turn,
                        "token": "t",
                        "channel": "vita_chat",
                        "expires_at": _expires(minutes),
                        "tool": CAPTURE_PROPOSE_TOOLS[0],
                    }
                ],
            },
        )

    history = [
        HumanMessage(content="turno 1"),
        proposal("viejo"),
        HumanMessage(content="turno 2"),
        proposal("vigente"),
        proposal("expirado", minutes=-1),
        HumanMessage(content="turno 3 (actual)"),
    ]
    assert [p["turn_id"] for p in previous_turn_proposals(history, 5)] == ["vigente"]
    assert previous_turn_proposals(history, 0) == []


# --- Runtime Vita: la captura usa el planificador en los tres canales ------------------


@pytest.mark.parametrize(
    "channel,explicit",
    [("text", False), ("voice", False), ("whatsapp", False), ("whatsapp", True)],
)
async def test_runtime_enruta_la_captura_al_planificador_con_tools(monkeypatch, channel, explicit):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from app.agents.prompts import WHATSAPP_FORMAT_POLICY, WHATSAPP_SCOPE_POLICY
    from app.vita import runtime
    from tests.test_runtime_registry import AGENT_ID, VERSION_ID, make_session_with_row

    checkpoint = MemorySaver()
    responses = [
        call("record_measurement", WEIGHT, "p-1"),
        AIMessage(content="¿Confirmas 80,5 kg?"),
    ]
    model = RecordingFakeModel(responses=responses)
    registry = AgentRuntimeRegistry(
        model_factory=lambda **_: model, checkpointer_factory=lambda: checkpoint
    )
    monkeypatch.setattr(runtime, "runtime_registry", registry)
    monkeypatch.setattr(runtime, "get_chat_model", lambda **_: model)
    monkeypatch.setattr(
        runtime,
        "read_catalog",
        AsyncMock(
            return_value=[
                {
                    "id": AGENT_ID,
                    "runtimeKey": AGENT_ID,
                    "slug": "nutricion",
                    "name": "Nutrición",
                    "versionId": VERSION_ID,
                    "versionNumber": 1,
                    # El backend solo publica texto/voz; WhatsApp hereda texto.
                    "routing": {"keywords": [], "topics": [], "channels": ["text", "voice"]},
                }
            ]
        ),
    )
    propose = AsyncMock(return_value=(True, {"token": TOKEN, "expiresAt": _expires(), "data": {}}))
    monkeypatch.setattr("app.tools.vita_capture.post_capture", propose)

    @asynccontextmanager
    async def unlocked(_):
        yield

    monkeypatch.setattr("app.vita.locking.thread_guard", unlocked)
    cfg = config(channel)
    if channel == "voice":
        cfg["configurable"]["user_message_id"] = "voice:s1:1:user"
    text = "Registra mi peso de 80,5 kg"
    turn = await runtime.resolve_turn(
        user_id=OWNER,
        text=text,
        session=make_session_with_row({"provider": "openai", "model": "m", "tools": []}),
        base_graph=build_graph(model=model, checkpointer=checkpoint),
        config=cfg,
        explicit=AGENT_ID if explicit else None,
        channel=channel,
    )
    assert turn.agent_id == (AGENT_ID if explicit else "base")
    result = await turn.graph.ainvoke({"input": text, "agent": turn.agent_id}, config=cfg)
    assert result["tools_used"] == ["record_measurement"]
    (_, user, body, _), _ = propose.await_args
    assert (
        user == OWNER
        and body["channel"]
        == {
            "text": "vita_chat",
            "voice": "vita_voice",
            "whatsapp": "vita_whatsapp",
        }[channel]
    )
    planner = [m.content for m in model.prompts[0] if m.type == "system"]
    assert (WHATSAPP_FORMAT_POLICY in planner) is (channel == "whatsapp")
    assert (planner[0] == WHATSAPP_SCOPE_POLICY) or channel != "whatsapp"
    assert not has_pending_proposals({}) and has_pending_proposals(result)


@pytest.mark.parametrize(
    "text,name,args,fields",
    [
        (
            "Ya tomé Prueba a demanda",
            "record_prn_dose",
            {"name": "Prueba"},
            {"prnName": "Prueba"},
        ),
        (
            "I took Prueba as needed",
            "record_prn_dose",
            {"name": "Prueba"},
            {"prnName": "Prueba"},
        ),
        (
            "Ayer completé mi ejercicio",
            "complete_exercise",
            {"when": "yesterday"},
            {"day": 40, "minutes": 17, "localDate": "2026-12-11"},
        ),
        (
            "Mark protocol chest",
            "complete_protocol_step",
            {"step": "chest"},
            {"step": "chest", "localDate": "2026-12-12"},
        ),
        (
            "Quiero que me registres un vaso de agua",
            "record_water",
            {"amount_ml": 250},
            {"amountMl": 250},
        ),
        (
            "Registra dolor de cabeza leve",
            "record_symptom",
            {"symptom": "dolor de cabeza", "severity": "mild"},
            {"symptom": "dolor de cabeza", "severity": "mild"},
        ),
        (
            "Pospón el recordatorio de mi toma pendiente 15 minutos",
            "snooze_dose",
            {"dose_id": OWNER, "scheduled_at": "2026-12-12T09:00:00Z", "snooze_minutes": 15},
            {"scheduledAt": "2026-12-12T09:00:00Z", "snoozeMinutes": 15},
        ),
        (
            "Snooze reminder 15 minutes",
            "snooze_dose",
            {"dose_id": OWNER, "scheduled_at": "2026-12-12T09:00:00Z", "snooze_minutes": 15},
            {"scheduledAt": "2026-12-12T09:00:00Z", "snoozeMinutes": 15},
        ),
    ],
)
async def test_mobile_capture_proposals(backend, text, name, args, fields):
    from app.api.routes.chat import _public_actions

    requests, server = backend
    assert capture_query(text)

    async def propose(request):
        data = json.loads(request.content)
        if name == "complete_exercise":
            assert data.pop("yesterday") is True
            data["protocol"] = {**fields, "step": "exercise"}
        if name == "complete_protocol_step":
            assert data.pop("step") == "chest"
            data["protocol"] = fields
        if name == "record_water":
            data["program"] = {"meal": data.pop("meal")}
        return httpx.Response(200, json={"token": TOKEN, "expiresAt": _expires(), "data": data})

    server["propose"] = propose
    graph, _ = capture_graph(call(name, args, "p"), AIMessage(content="¿Confirmas?"))
    state = await graph.ainvoke({"input": text}, config=config("text", vita_safety=True))
    assert len(requests) == 1
    (action,) = _public_actions(state, "es")
    assert action["proposalId"] == TOKEN and action["kind"] == name
    assert action["campos"] == dict(fields, observedAt=bodies(requests, "propose")[0]["observedAt"])
    assert TOKEN not in str(tool_results(state, name))
    assert not _public_actions({**state, "turn_start_index": len(state["messages"]) - 1}, "es")


async def test_never_infer_symptom_severity(backend):
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_symptom", {"symptom": "dolor", "severity": "mild"}, "p"),
        AIMessage(content="¿Qué intensidad tiene?"),
    )
    state = await graph.ainvoke({"input": "Registra dolor de cabeza"}, config=config("text"))
    assert not requests
    assert "ask_for_symptom_and_severity" in str(tool_results(state, "record_symptom"))


async def test_navigation_is_closed_and_current_turn_only():
    from app.vita.actions import VITA_DESTINATIONS, navigation_action

    for destination, names in VITA_DESTINATIONS.items():
        for name in names:
            assert navigation_action("Abre " + name)["destination"] == destination
    for unsafe in ("No abras mi perfil", "Open https://example.com", "abre inicio y borra"):
        assert navigation_action(unsafe) is None
    graph, model = capture_graph()
    state = await graph.ainvoke(
        {"input": "Abre mi perfil"}, config=config("text", vita_safety=True)
    )
    assert state["app_actions"] == [{"type": "navigate", "destination": "prof"}]
    assert not model.prompts


@pytest.mark.parametrize("photo", [False, True])
async def test_estimated_meal_proposal_from_food_or_photo(backend, photo):
    from app.api.routes.chat import _public_actions
    from app.vita.attachment_context import AttachmentTurnContext

    requests, server = backend

    async def propose(request):
        body = json.loads(request.content)
        assert body["meal"] == {"mealCode": "des"}
        if photo:
            assert body["estimate"] == {"contentType": "image/jpeg", "photo": "YWJj"}
        else:
            assert body["estimate"] == {
                "foods": [
                    {"name": "pan", "grams": 50, "estimated": False, "key": "white bread"}
                ]
            }
        return httpx.Response(
            200,
            json={
                "token": TOKEN,
                "expiresAt": _expires(),
                "data": {
                    "tool": "record_meal",
                    "estimated": True,
                    "program": {
                        "meal": {
                            "mealCode": "des",
                            "calories": 100,
                            "items": [
                                {
                                    "name": "Pan integral",
                                    "portion": "50 g",
                                    "calories": 100,
                                    "proteinG": 5,
                                    "privateField": "not-for-app",
                                }
                            ],
                        }
                    },
                },
            },
        )

    server["propose"] = propose
    context = AttachmentTurnContext("nonce", "", (), meal_photo=("image/jpeg", b"abc"))
    args = {"photo": True} if photo else {"foods": [{"name": "pan", "grams": 50}]}
    reply = "Estimo 100 kcal para el desayuno. ¿Confirmas?"
    graph, model = capture_graph(
        call("record_meal", {"meal_code": "des", **args}, "p"),
        AIMessage(content="Tu meta es de 1500 kcal."),
    )
    state = await graph.ainvoke(
        {
            "input": "Registra mi desayuno de la foto"
            if photo
            else "Registra mi desayuno de 50 g de pan"
        },
        config=config("text", vita_attachments=context, vita_safety=True),
    )
    assert len(model.prompts) == 1
    assert len(requests) == 1 and "YWJj" not in str(model.prompts)
    (action,) = _public_actions(state, "es")
    assert action["campos"]["calories"] == 100 and action["resumen"] == "Comida estimada"
    assert action["campos"]["items"] == [
        {"name": "Pan integral", "portion": "50 g", "calories": 100, "proteinG": 5}
    ]
    assert "Pan integral" not in str([m.content for prompt in model.prompts for m in prompt])
    assert state["messages"][-1].content == reply


async def test_model_grams_are_replaced_by_the_server_portion(backend):
    """El modelo no fija la cantidad: si la persona no dijo gramos, la estima el servidor."""
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_meal", {"meal_code": "des", "foods": [{"name": "pan", "grams": 50}]}, "p"),
        AIMessage(content="¿Qué cantidad?"),
    )
    await graph.ainvoke({"input": "Registra mi desayuno de pan"}, config=config("text"))
    (food,) = bodies(requests, "propose")[0]["estimate"]["foods"]
    assert food == {"name": "pan", "grams": 27, "estimated": True, "key": "white bread"}


async def test_model_cannot_add_foods_nobody_mentioned(backend):
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_meal", {"meal_code": "des", "foods": [{"name": "queso"}]}, "p"),
        AIMessage(content="¿Qué comiste?"),
    )
    state = await graph.ainvoke({"input": "Registra mi desayuno de pan"}, config=config("text"))
    assert not requests
    assert "vita_capture_food_not_said" in str(tool_results(state, "record_meal"))


@pytest.mark.parametrize(
    "text",
    [
        "Cierra mi día. Adherencia 90%, sueño 7, energía 4, dolor 0,"
        " ejercicio sí, síntomas ninguno",
        "Close my day. Adherence 90%, sleep 7, energy 4, pain 0, exercise yes, symptoms none",
    ],
)
async def test_close_day_requires_explicit_report_and_confirmation(backend, text):
    from app.api.routes.chat import _public_actions
    from app.tools.vita_capture import matches_day_report

    requests, server = backend
    arguments = dict(
        adherence_percent=90, sleep_hours=7, energy=4, pain=0, completed_exercise=True, symptoms=[]
    )
    assert capture_query(text)
    assert matches_day_report(text, arguments)
    assert not matches_day_report(text, dict(arguments, pain=1))
    assert not matches_day_report(text, dict(arguments, symptoms=["mareo"]))
    assert not matches_day_report(text.split(",")[0], arguments)
    closure = dict(
        adherence=0.9, sleepHours=7, energy=4, pain=0, completedExercise=True, symptoms=[]
    )

    async def propose(request):
        data = json.loads(request.content)
        assert data["closure"] == closure
        data["protocol"] = dict(day=41, step="close", localDate="2026-12-12")
        return httpx.Response(200, json={"token": TOKEN, "expiresAt": _expires(), "data": data})

    server["propose"] = propose
    graph, _ = capture_graph(call("close_day", arguments, "p"), AIMessage(content="¿Confirmas?"))
    lang = "en" if text.startswith("Close") else "es"
    state = await graph.ainvoke(
        {"input": text}, config=config("text", vita_safety=True, language=lang)
    )
    assert len(requests) == 1 and bodies(requests, "propose")
    (action,) = _public_actions(state, lang)
    assert action["kind"] == "close_day"
    assert closure.items() <= action["campos"].items()
    from app.safety.vita_delivery import classify_output

    answer = state["messages"][-1].content
    turn = state["messages"][:-1]
    assert ("Can you confirm" if lang == "en" else "¿Confirmas") in answer
    assert "90%" in answer and "4/5" in answer and "0/10" in answer
    assert classify_output(answer.replace("90%", "95%"), turn=turn) == "unverified_activity"
    assert classify_output(answer, turn=turn[-1:]) == "unverified_activity"
    assert classify_output("Tu adherencia es 90%.", turn=turn) == "unverified_activity"
    assert not bodies(requests, "confirm")


@pytest.mark.parametrize(
    ("language", "text", "answer"),
    [
        (
            "es",
            "Completé mi ejercicio de hoy",
            "¿Confirmas que registre tu sesión del 2026-12-12 (30 minutos)?",
        ),
        (
            "en",
            "I completed my exercise today",
            "Can you confirm the record of your session on 2026-12-12 (30 minutes)?",
        ),
    ],
)
async def test_exercise_proposal_mentions_only_the_confirmable_session(
    backend, language, text, answer
):
    from app.api.routes.chat import _public_actions
    from app.safety.vita_delivery import classify_output

    requests, server = backend

    async def propose(request):
        data = json.loads(request.content)
        data["protocol"] = {"step": "exercise", "day": 41, "localDate": "2026-12-12", "minutes": 30}
        return httpx.Response(200, json={"token": TOKEN, "expiresAt": _expires(), "data": data})

    server["propose"] = propose
    graph, _ = capture_graph(
        call("complete_exercise", {"when": "today"}, "p"), AIMessage(content="No")
    )
    state = await graph.ainvoke(
        {"input": text}, config=config("text", vita_safety=True, language=language)
    )
    assert len(requests) == 1
    assert state["messages"][-1].content == answer
    assert _public_actions(state, language)[0]["kind"] == "complete_exercise"
    turn = state["messages"][:-1]
    assert classify_output(answer.replace("30", "31"), turn=turn) == "engine_decision"
    assert classify_output("Aumenta tu sesión a 30 minutos.", turn=turn) == "engine_decision"
    assert classify_output("Tu plan incluye 30 minutos.", turn=turn) == "engine_decision"


async def test_unknown_food_requests_clarification_without_saving(backend):
    requests, transport = backend

    async def unknown(request):
        return httpx.Response(400, json={"errors": {"foods": ["VITA_CAPTURE_UNKNOWN_FOOD"]}})

    transport["propose"] = unknown
    graph, _ = capture_graph(
        call("record_meal", {"meal_code": "des", "foods": [{"name": "pan", "grams": 50}]}, "p"),
        AIMessage(content="¿Qué tipo de pan comiste?"),
    )
    state = await graph.ainvoke(
        {"input": "Registra mi desayuno de 50 g de pan"}, config=config("text")
    )
    (result,) = tool_results(state, "record_meal")
    assert result["code"] == "vita_capture_unknown_food"
    assert "No pidas gramos" in result["message"]
    assert not result["saved"] and not bodies(requests, "confirm")


@pytest.mark.parametrize(
    "text",
    [
        "No tomé Prueba a demanda",
        "¿Puedo tomar Prueba a demanda?",
        "Tomé Otra a demanda",
        "Tomé Prueba",
        "I did not take Prueba as needed",
        "Tomé Prueba a demanda ayer",
    ],
)
async def test_prn_requires_exact_declaration(backend, text):
    requests, _ = backend
    graph, _ = capture_graph(
        call("record_prn_dose", {"name": "Prueba"}, "p"), AIMessage(content="Sin registro.")
    )
    state = await graph.ainvoke({"input": text}, config=config("text"))
    assert not requests and not has_pending_proposals(state)


@pytest.mark.parametrize("code", ["VITA_CAPTURE_PRN_INTERVAL", "VITA_CAPTURE_PRN_LIMIT"])
async def test_prn_conflict_has_no_proposal_or_advice(backend, code):
    requests, server = backend

    async def conflict(request):
        return httpx.Response(409, json={"detail": code})

    server["propose"] = conflict
    graph, _ = capture_graph(
        call("record_prn_dose", {"name": "Prueba"}, "p"), AIMessage(content="Ya lo guardé")
    )
    state = await graph.ainvoke(
        {"input": "Tomé Prueba a demanda"}, config=config("text", vita_safety=True)
    )
    assert "Consulta con tu médico" in state["messages"][-1].content
    assert not has_pending_proposals(state)
    assert not bodies(requests, "confirm")


async def test_prn_confirmed_in_next_turn_only(backend):
    requests, server = backend

    async def propose(request):
        data = {"prnName": "Prueba", "prnRegimenId": "private-id"}
        return httpx.Response(200, json={"token": TOKEN, "expiresAt": _expires(), "data": data})

    server["propose"] = propose
    graph, _ = capture_graph(
        call("record_prn_dose", {"name": "Prueba"}, "p"),
        AIMessage(content="¿Confirmas?"),
        call("confirm_capture", {"confirmed": True}, "c"),
        AIMessage(content="Guardado."),
    )
    state = await graph.ainvoke({"input": "Tomé Prueba a demanda"}, config=config("text"))
    [proposal] = tool_results(state, "record_prn_dose")
    assert proposal["data"] == {"prnName": "Prueba"}
    assert not bodies(requests, "confirm")
    await graph.ainvoke({"input": "sí"}, config=config("text", execution="exec-2"))
    [confirmation] = bodies(requests, "confirm")
    assert confirmation["token"] == TOKEN


@pytest.mark.parametrize(
    ("text", "language", "label"),
    [
        ("Tomé mi pastilla de Metformina", "es", "Metformina"),
        ("Tomé mi pastilla de Metfornina", "es", "Metformina"),
        ("Tomé mi pastilla de Met formina", "es", "Metformina"),
        ("I took my dose of Metphormina", "en", "Metformina"),
        ("Tomé mi pastilla de Metfornina", "es", None),
    ],
)
async def test_voice_named_dose_requires_confirmation(backend, text, language, label):
    from langchain_core.tools import tool

    requests, setup = backend
    scheduled = "2026-12-12T09:00:00Z"
    dose = dict(doseId=OWNER, scheduledAt=scheduled, status="pending", occurredAt=None)
    treatment = dict(
        id=OWNER,
        name="Metformina",
        productType="medication",
        dosage=1,
        unit="mg",
        route="oral",
        timeZone="UTC",
        times=["09:00"],
        startDate="2026-01-01",
        endDate=None,
        doses=[dose],
    )

    @tool("get_my_medications")
    def read() -> str:
        """Tratamientos sintéticos del titular."""
        items = [treatment] if label else [treatment, {**treatment, "name": "Metformino"}]
        return json.dumps(
            dict(
                status="ok",
                data=dict(asOf=scheduled, timeZone="UTC", localDate="2026-12-12", treatments=items),
            )
        )

    async def propose(request):
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json=dict(
                token=TOKEN, expiresAt=_expires(), requiresAdditionalConfirmation=False, data=body
            ),
        )

    setup["propose"] = propose
    graph = build_graph(
        model=RecordingFakeModel(responses=[AIMessage(content="Sin datos")]),
        tools=[read, TOOLS_BY_NAME["record_medication_dose"]],
        checkpointer=MemorySaver(),
        final_after_tools=True,
    )
    state = await graph.ainvoke(
        {"input": text},
        config=config(
            "voice",
            voice_user_text=text,
            user_message_id="voice:s1:3:user",
            vita_safety=True,
            language=language,
        ),
    )
    assert not bodies(requests, "confirm")
    if label:
        [body] = bodies(requests, "propose")
        assert body["doseId"] == OWNER and body["status"] == "taken"
        assert has_pending_proposals(state)
        assert label in state["messages"][-1].content
        assert "?" in state["messages"][-1].content
    else:
        assert not bodies(requests, "propose")
        assert not has_pending_proposals(state)


async def test_voice_snooze_reads_then_proposes_before_final_answer(backend):
    from langchain_core.tools import tool

    requests, _ = backend

    @tool("get_my_medications")
    def read() -> str:
        """Synthetic pending occurrence."""
        return json.dumps(
            {
                "status": "ok",
                "data": {
                    "treatments": [
                        {
                            "doses": [
                                {
                                    "doseId": OWNER,
                                    "scheduledAt": "2026-12-12T09:00:00Z",
                                    "status": "pending",
                                }
                            ]
                        }
                    ]
                },
            }
        )

    model = RecordingFakeModel(
        responses=[
            call("get_my_medications", {}, "r"),
            call(
                "snooze_dose",
                {"dose_id": OWNER, "scheduled_at": "2026-12-12T09:00:00Z", "snooze_minutes": 15},
                "s",
            ),
            AIMessage(content="¿Confirmas que posponga el aviso?"),
        ]
    )
    graph = build_graph(
        model=model,
        tools=[read, TOOLS_BY_NAME["snooze_dose"]],
        checkpointer=MemorySaver(),
        final_after_tools=True,
    )
    text = "Pospón el recordatorio de mi toma pendiente 15 minutos"
    state = await graph.ainvoke(
        {"input": text},
        config=config(
            "voice", voice_user_text=text, user_message_id="voice:s1:3:user", vita_safety=True
        ),
    )
    [proposal] = bodies(requests, "propose")
    assert proposal["doseId"] == OWNER and proposal["snoozeMinutes"] == 15
    assert has_pending_proposals(state)
    assert not bodies(requests, "confirm")


@pytest.mark.parametrize(
    ("language", "text", "answer", "symptom"),
    [
        ("es", "Me tomé un acetaminofén porque me dolía la cabeza", "Sí, leve", "dolor de cabeza"),
        ("en", "I took acetaminophen for a headache", "Yes, mild", "headache"),
    ],
)
@pytest.mark.parametrize("channel", ["text", "voice"])
async def test_report_without_prn_offers_symptom(
    backend, monkeypatch, language, text, answer, symptom, channel
):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from app.api.routes.chat import _public_actions
    from app.safety.vita_delivery import protected_input_reason
    from app.vita import runtime
    from app.vita.routing import capture_query

    assert capture_query(text)
    assert not protected_input_reason(text)
    requests, server = backend

    async def propose(request):
        data = json.loads(request.content)
        if data["tool"] == "record_prn_dose":
            return httpx.Response(404, json={"detail": "VITA_CAPTURE_PRN_UNAVAILABLE"})
        return httpx.Response(200, json={"token": TOKEN, "expiresAt": _expires(), "data": data})

    server["propose"] = propose
    graph, model = capture_graph(AIMessage(content="Unexpected model response"))

    @asynccontextmanager
    async def unlocked(_):
        yield

    monkeypatch.setattr("app.vita.locking.thread_guard", unlocked)
    monkeypatch.setattr(runtime, "get_chat_model", lambda **_: model)
    monkeypatch.setattr(runtime, "read_catalog", AsyncMock(return_value=[]))
    monkeypatch.setattr(get_settings(), "vita_capture_enabled", True)

    async def invoke(msg, n):
        extra = (
            {"voice_user_text": msg, "user_message_id": f"voice:s1:{n}:user"}
            if channel == "voice"
            else {}
        )
        cfg = config(channel, execution=f"exec-{n}", language=language, vita_safety=True, **extra)
        turn = await runtime.resolve_turn(
            user_id=OWNER, text=msg, session=None, base_graph=graph, config=cfg, channel=channel
        )
        return await turn.graph.ainvoke({"input": msg, "agent": turn.agent_id}, config=cfg)

    first = await invoke(text, 1)
    reply = first["messages"][-1].content
    assert ("pauta a demanda" if language == "es" else "as-needed") in reply
    assert ("leve" if language == "es" else "mild") in reply
    assert not _public_actions(first, language)
    second = await invoke(answer, 2)
    [prn, report] = bodies(requests, "propose")
    assert prn["prnName"] in text
    assert report["symptom"] == symptom and report["severity"] == "mild"
    assert _public_actions(second, language)[0]["kind"] == "record_symptom"
    assert not bodies(requests, "confirm")
    assert not model.prompts


@pytest.mark.parametrize(
    "text",
    [
        "No me tomé un acetaminofén porque me dolía la cabeza",
        "¿Me tomo un acetaminofén porque me duele la cabeza?",
        "Me tomé un acetaminofén porque me dolía la cabeza y no puedo respirar",
        "Me tomé un acetaminofén porque me dolía la cabeza. ¿Cuánto más tomo?",
        "Tomé agua por dolor de cabeza",
        "I did not take acetaminophen for a headache",
    ],
)
def test_no_implicit_prn_from_questions_negations_or_emergencies(text):
    from app.vita.routing import headache_intake

    assert headache_intake(text) is None


async def test_natural_report_has_prn_proposal_before_explicit_confirmation(backend):
    from app.api.routes.chat import _public_actions

    requests, server = backend

    async def propose(request):
        data = json.loads(request.content)
        assert data["prnName"] == "acetaminofén"
        assert not {"dosage", "slotId", "scheduledAt", "doseId"} & data.keys()
        return httpx.Response(200, json={"token": TOKEN, "expiresAt": _expires(), "data": data})

    async def confirm(request):
        assert json.loads(request.content)["token"] == TOKEN
        return httpx.Response(200, json={"receiptId": OWNER, "entityType": "prn_intake"})

    server.update(propose=propose, confirm=confirm)
    graph, _ = capture_graph(
        call("confirm_capture", {"confirmed": True}, "c"), AIMessage(content="Registro guardado.")
    )
    state = await graph.ainvoke(
        {"input": "Me tomé un acetaminofén porque me dolía la cabeza"},
        config=config("text", vita_safety=True),
    )
    [action] = _public_actions(state, "es")
    assert action["kind"] == "record_prn_dose"
    assert action["campos"]["prnName"] == "acetaminofén"
    assert not bodies(requests, "confirm")
    confirmed = await graph.ainvoke(
        {"input": "sí"}, config=config("text", execution="exec-2", vita_safety=True)
    )
    [result] = tool_results(confirmed, "confirm_capture")
    assert result["saved"] and len(bodies(requests, "confirm")) == 1


async def test_prn_server_outage_does_not_claim_absent_regimen(backend):
    requests, server = backend

    async def unavailable(request):
        return httpx.Response(503, json={})

    server["propose"] = unavailable
    graph, _ = capture_graph(AIMessage(content="Unexpected"))
    state = await graph.ainvoke(
        {"input": "Me tomé un acetaminofén porque me dolía la cabeza"},
        config=config("text", vita_safety=True),
    )
    assert "No pude consultar" in state["messages"][-1].content
    assert not bodies(requests, "confirm")


@pytest.mark.parametrize("channel", ["text", "voice"])
@pytest.mark.parametrize(
    ("text", "language", "duration", "words"),
    [
        ("Recuérdame mi medicamento en una hora", "es", 60, "una hora"),
        ("Avísame de tomar mi medicación en 30 minutos", "es", 30, "media hora"),
        ("Remind me to take my medication in an hour", "en", 60, "one hour"),
        ("Recuérdame mi pastilla en 15 minutos", "es", 15, "un cuarto de hora"),
    ],
)
async def test_nearest_reminder_requires_confirmation(
    backend, monkeypatch, channel, text, language, duration, words
):
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from app.api.routes.chat import _public_actions
    from app.vita import runtime
    from app.vita.routing import capture_query

    assert capture_query(text)
    requests, server = backend
    server["reminder"] = {
        "state": "pending",
        "timeZone": "America/Bogota",
        "doseId": OWNER,
        "asOf": "2026-12-14T00:06:00Z",
        "scheduledAt": "2026-12-13T23:00:00Z",
    }

    async def propose(request):
        data = json.loads(request.content)
        return httpx.Response(200, json={"token": TOKEN, "expiresAt": _expires(), "data": data})

    server["propose"] = propose
    graph, model = capture_graph(AIMessage(content="No alarms"))

    @asynccontextmanager
    async def unlocked(_):
        yield

    monkeypatch.setattr("app.vita.locking.thread_guard", unlocked)
    monkeypatch.setattr(runtime, "read_catalog", AsyncMock(return_value=[]))
    monkeypatch.setattr(runtime, "get_chat_model", lambda **kw: model)
    monkeypatch.setattr(get_settings(), "vita_capture_enabled", True)
    extra = (
        {"voice_user_text": text, "user_message_id": "voice:s1:3:user"}
        if channel == "voice"
        else {}
    )
    cfg = config(channel, language=language, vita_safety=True, **extra)
    turn = await runtime.resolve_turn(
        user_id=OWNER, text=text, session=None, base_graph=graph, config=cfg, channel=channel
    )
    state = await turn.graph.ainvoke({"input": text, "agent": turn.agent_id}, config=cfg)
    reply = state["messages"][-1].content
    assert words in reply and "18:00" in reply
    [action] = _public_actions(state, language)
    assert action["kind"] == "snooze_dose" and action["campos"]["snoozeMinutes"] == duration
    [proposal] = bodies(requests, "propose")
    assert proposal["doseId"] == OWNER and proposal["scheduledAt"] == "2026-12-13T23:00:00Z"
    assert not bodies(requests, "confirm") and not model.prompts


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ({"state": "none", "nextAt": "2026-12-14T01:00:00Z"}, "hoy a las 20:00"),
        ({"state": "none", "nextAt": "2026-12-14T13:00:00Z"}, "mañana a las 08:00"),
        ({"state": "none"}, "No veo otra toma"),
        ({"state": "snoozed", "snoozedUntil": "2026-12-14T00:15:00Z"}, "19:15"),
        ({"state": "ambiguous"}, "varias tomas"),
        ({"state": "unavailable"}, "No pude comprobar"),
        (
            {"state": "pending", "doseId": OWNER, "scheduledAt": "2026-12-14T01:00:00Z"},
            "No pude comprobar",
        ),
    ],
)
async def test_no_reminder_does_not_invent_due_dose(backend, target, expected):
    requests, server = backend
    server["reminder"] = {"timeZone": "America/Bogota", "asOf": "2026-12-14T00:06:00Z", **target}
    graph, model = capture_graph(AIMessage(content="No alarms"))
    state = await graph.ainvoke(
        {"input": "Recuérdame mi medicamento en una hora"}, config=config("text", vita_safety=True)
    )
    assert expected in state["messages"][-1].content
    assert not requests and not has_pending_proposals(state) and not model.prompts


@pytest.mark.parametrize(
    "request_text",
    [
        "No me recuerdes mi medicamento en una hora",
        "Recuérdame mi medicamento en dos horas",
        "Recuérdame mi medicamento en una hora y duplica la dosis",
        "Recuérdame mi medicamento en una hora, no puedo respirar",
        "Recuérdame llamar en una hora",
        "Don't remind me about my meds in an hour",
    ],
)
def test_nearest_reminder_is_only_for_explicit_allowed_delays(request_text):
    from app.vita.routing import reminder_minutes

    assert reminder_minutes(request_text) is None
