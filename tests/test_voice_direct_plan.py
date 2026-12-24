"""Ruta vita_voice completa: orden hablada, plan, propuesta y pasos publicados al dispositivo.

Solo son dobles el proveedor del modelo, BACK y el almacén de turnos. `choose`, `resolve_turn`,
el grafo, las herramientas y la publicación son los reales.
"""

import json
from contextlib import asynccontextmanager
from hashlib import sha256
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.api.routes import vita_voice
from app.core.config import get_settings
from app.vita import runtime
from app.vita.capture import (
    OTHER_CALL_POLICY,
    PENDING_ARTIFACT,
    bare_confirmation,
    has_pending_proposals,
    other_call_proposal,
    previous_turn_proposals,
)
from app.vita.pilot import PilotPlan
from app.voice import client_ui
from app.voice.context import sign_context
from app.voice.order import Operation, Sequence
from tests.test_vita_capture import OWNER, TOKEN, _expires, backend, bodies  # noqa: F401
from tests.test_vita_voice import SECRET, RecordingFakeModel, body, post, rig  # noqa: F401

UI = [{"type": "function", "function": {"name": "vita_ui"}}]
MEAL = {"name": "record_meal", "id": "meal",
        "args": {"meal_code": "alm", "foods": [{"name": "arroz", "grams": 150}]}}


@pytest.fixture
def voice(rig, backend, monkeypatch):  # noqa: F811
    """Cuenta por separado las decisiones del planificador y las del agente."""
    requests, state = backend
    settings = get_settings()
    rig.store.record.version_id = "fixture"
    rig.store.record.user_id = OWNER
    for name, value in {
        "vita_elevenlabs_version_id": "fixture",
        "vita_pilot_enabled": True,
        "vita_capture_enabled": True,
    }.items():
        monkeypatch.setattr(settings, name, value)

    async def propose(request):
        sent = json.loads(request.content)
        data = {"tool": sent["tool"]}
        data.update({k: sent[k] for k in ("metricCode", "value", "unitCode") if k in sent})
        if "meal" in sent:
            meal = {k: v for k, v in sent["meal"].items() if k != "foods"}
            if sent["tool"] == "record_meal":
                meal["calories"] = 195
                data["estimated"] = True
            data["program"] = {"meal": meal}
        return httpx.Response(200, json={
            "token": TOKEN, "expiresAt": _expires(), "data": data,
            "requiresAdditionalConfirmation": state["unusual"],
        })

    state["propose"] = propose

    @asynccontextmanager
    async def unlocked(_):
        yield

    planner = Mock()
    planner.ainvoke = AsyncMock()
    rig.planner = planner.ainvoke
    chat = Mock()
    chat.with_structured_output.return_value = planner
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **_: chat)
    rig.agent = RecordingFakeModel(responses=[AIMessage(content="Sin decisión")])
    rig.bound = Mock()
    bind = RecordingFakeModel.bind_tools

    def record(self, tools, **kwargs):
        rig.bound([tool.name for tool in tools])
        return bind(self, tools, **kwargs)

    monkeypatch.setattr(RecordingFakeModel, "bind_tools", record)
    monkeypatch.setattr("app.vita.locking.thread_guard", unlocked)
    monkeypatch.setattr(runtime, "read_catalog", AsyncMock(return_value=[]))
    monkeypatch.setattr(runtime, "get_chat_model", lambda **_: rig.agent)
    rig.rag = AsyncMock(return_value=["kb-global"])
    monkeypatch.setattr(runtime, "resolve_knowledge_base_ids", rig.rag)
    rig.classifier = AsyncMock(return_value=None)
    monkeypatch.setattr(runtime, "classify", rig.classifier)
    monkeypatch.setattr(vita_voice, "resolve_turn", runtime.resolve_turn)
    rig.pilot = {"screen": "home", "revision": 2}
    monkeypatch.setattr(vita_voice, "pilot_context", AsyncMock(side_effect=lambda *_: rig.pilot))
    rig.publish = AsyncMock(return_value={})
    monkeypatch.setattr(vita_voice, "pilot_exchange", rig.publish)
    rig.requests, rig.back = requests, state
    return rig


def plan(voice, *steps):
    voice.planner.return_value = Sequence(steps=[Operation(op=o, value=v) for o, v in steps])


def published(voice):
    return [c.args[2]["steps"] for c in voice.publish.await_args_list]


def calls(voice):
    return voice.planner.await_count + len(voice.agent.prompts)


async def say(voice, *turns, ordinal=1):
    """`turns` alterna titular y Vita, como el historial que reenvía el proveedor."""
    payload = body("x", tools=UI)
    payload["messages"] = [
        {"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(turns)
    ]
    response = await post(voice, payload, headers={**voice.headers, "X-Vita-Turn": str(ordinal)})
    assert response.status_code == 200, response.text
    assert '"error"' not in response.text
    return response.text


@pytest.mark.parametrize(
    "text,route,language,reply",
    [
        ("Llévame a mi plan", "wellness-plan", "es", "Voy a abrir esa pantalla."),
        ("Abre ejercicio", "wellness-exercise", "es", "Voy a abrir esa pantalla."),
        ("Abre alimentación", "wellness-diet", "es", "Voy a abrir esa pantalla."),
        ("Take me to my plan", "wellness-plan", "en", "I'll open that screen."),
        ("Open exercise", "wellness-exercise", "en", "I'll open that screen."),
    ],
)
async def test_navigation_uses_one_decision(voice, text, route, language, reply):
    voice.store.record.language = language
    plan(voice, (route, ""))
    spoken = await say(voice, text)
    assert reply in spoken
    assert published(voice) == [[{"type": "navigate", "destination": route}]]
    assert calls(voice) <= 1 and not voice.agent.prompts
    voice.rag.assert_not_awaited()
    voice.classifier.assert_not_awaited()
    assert not voice.requests


async def test_navigation_without_device_channel_is_not_promised(voice):
    """El dispositivo deja de responder entre el plan y la entrega."""
    vita_voice.pilot_context.side_effect = [voice.pilot, None]
    plan(voice, ("wellness-plan", ""))
    spoken = await say(voice, "Llévame a mi plan")
    assert "No puedo abrir esa pantalla desde aquí" in spoken and "Voy a abrir" not in spoken
    voice.publish.assert_not_awaited()


@pytest.mark.parametrize(
    "text,step,language,reply,sent",
    [
        ("Tomé 250 mililitros", ("record_water", "250"), "es",
         "¿Confirmas que registre 250 ml de agua?",
         {"meal": {"mealCode": "agua", "amountMl": 250}}),
        ("I drank 250 milliliters", ("record_water", "250"), "en",
         "Can you confirm logging 250 ml of water?",
         {"meal": {"mealCode": "agua", "amountMl": 250}}),
        ("Hoy estoy en 72.5 kilos de peso", ("record_measurement", "72.5"), "es",
         "¿Confirmas que registre tu peso: 72,5 kg?",
         {"metricCode": "weight", "value": 72.5, "unitCode": "kg"}),
        ("My weight is 72 kilos", ("record_measurement", "72"), "en",
         "Can you confirm logging your weight: 72 kg?",
         {"metricCode": "weight", "value": 72, "unitCode": "kg"}),
    ],
)
async def test_complete_capture_uses_one_decision(voice, text, step, language, reply, sent):
    voice.store.record.language = language
    plan(voice, step)
    spoken = await say(voice, text)
    assert reply in spoken
    [proposal] = bodies(voice.requests, "propose")
    assert {k: proposal[k] for k in sent} == sent
    assert not bodies(voice.requests, "confirm")
    [[action]] = published(voice)
    assert (action["kind"], action["proposalId"]) == (step[0], TOKEN)
    assert calls(voice) == 1 and not voice.agent.prompts


@pytest.mark.parametrize("step", [("record_water", "400"), ("record_water", ""), ("clarify", "")])
@pytest.mark.parametrize(
    "text,amount",
    [("Registra dos vasos de agua", 500), ("I drank two glasses of water", 500),
     ("Tomé un vaso de agua", 250)],
)
async def test_glasses_are_counted_by_code(voice, step, text, amount):
    plan(voice, step)
    await say(voice, text)
    assert bodies(voice.requests, "propose")[0]["meal"]["amountMl"] == amount
    assert calls(voice) == 1


async def test_glass_with_its_own_size_keeps_the_plan(voice):
    plan(voice, ("record_water", "600"))
    await say(voice, "Tomé dos vasos de agua de 300 ml")
    assert bodies(voice.requests, "propose")[0]["meal"]["amountMl"] == 600


async def test_capture_then_route_publishes_both_in_order(voice):
    plan(voice, ("record_water", "250"), ("wellness-exercise", ""))
    await say(voice, "Tomé 250 mililitros y llévame a ejercicio")
    [[capture, route]] = published(voice)
    assert capture["kind"] == "record_water"
    assert route == {"type": "navigate", "destination": "wellness-exercise"}
    assert calls(voice) == 1


async def test_other_moment_is_left_to_the_full_schema(voice):
    """El plan no lleva fecha: proponerlo directo lo registraría como de ahora."""
    plan(voice, ("record_water", "250"))
    await say(voice, "Ayer tomé 250 mililitros")
    assert voice.agent.prompts and not voice.requests


@pytest.mark.parametrize("step", [("record_meal", "alm"), ("complete_exercise", "")])
async def test_capture_never_retrieves_knowledge(voice, step):
    plan(voice, step)
    await say(voice, "Hice lo que tocaba, déjalo listo")
    voice.rag.assert_not_awaited()
    voice.classifier.assert_not_awaited()
    offered = voice.bound.call_args.args[0]
    assert step[0] in offered and "retrieve_knowledge" not in offered


async def test_model_proposal_is_published_without_its_plan(voice):
    plan(voice, ("record_meal", "alm"))
    voice.agent.responses = [AIMessage(content="", tool_calls=[MEAL])]
    spoken = await say(voice, "Almorcé 150 gramos de arroz, la verdad muy rico")
    assert "Estimo 195 kcal para el almuerzo. ¿Confirmas?" in spoken
    [[action]] = published(voice)
    assert action["kind"] == "record_meal" and action["proposalId"] == TOKEN


async def test_direct_route_to_the_agent_also_publishes(voice):
    """«Registra mi desayuno…» no pasa por el planificador ni el modelo llama a plan_ui_actions."""
    call = {**MEAL, "args": {**MEAL["args"], "meal_code": "des"}}
    voice.agent.responses = [AIMessage(content="", tool_calls=[call])]
    await say(voice, "Registra mi desayuno, 150 gramos de arroz")
    [[action]] = published(voice)
    assert action["kind"] == "record_meal"
    assert calls(voice) == 1


async def test_missing_field_asks_and_keeps_the_order(voice):
    plan(voice, ("record_water", ""))
    question = "¿Cuánta agua tomaste, en vasos o mililitros?"
    assert question in await say(voice, "Ya me hidraté")
    voice.publish.assert_not_awaited()
    assert not voice.agent.prompts
    plan(voice, ("record_water", "500"))
    await say(voice, "Ya me hidraté", question, "500 mililitros", ordinal=2)
    assert bodies(voice.requests, "propose")[0]["meal"]["amountMl"] == 500
    assert calls(voice) == 2


async def test_model_question_about_a_capture_keeps_the_order(voice):
    plan(voice, ("record_meal", "alm"))
    question = "¿Cuántos gramos de arroz fueron?"
    voice.agent.responses = [AIMessage(content=question)]
    await say(voice, "Almorcé arroz")
    await say(voice, "Almorcé arroz", question, "Unos 150 gramos", ordinal=2)
    assert "Almorcé arroz" in str(voice.planner.await_args)


async def propose_water(voice):
    plan(voice, ("record_water", "250"))
    await say(voice, "Tomé 250 mililitros")
    voice.planner.reset_mock()
    return "¿Confirmas que registre 250 ml de agua?"


async def test_spoken_yes_confirms_without_a_decision(voice):
    question = await propose_water(voice)
    voice.pilot = {**voice.pilot, "ready": sha256(TOKEN.encode()).hexdigest()}
    voice.agent.responses = [AIMessage(content="Listo.")]
    await say(voice, "Tomé 250 mililitros", question, "Sí, confirmo", ordinal=2)
    assert len(bodies(voice.requests, "confirm")) == 1
    voice.planner.assert_not_awaited()


@pytest.mark.parametrize(
    "language,draft,final",
    [("es", "Sí", "Sí, confirmo"), ("en", "Yes", "Yes, save it")],
)
async def test_yes_repeated_by_the_provider_still_confirms_once(
    voice, language, draft, final
):
    """El primer «sí» quedó en el hilo como borrador y el proveedor lo reemplaza."""
    voice.store.record.language = language
    question = await propose_water(voice)
    voice.pilot = {**voice.pilot, "ready": sha256(TOKEN.encode()).hexdigest()}
    config = {"configurable": {"thread_id": f"{OWNER}::{voice.store.record.thread_id}"}}
    sid = voice.store.record.id
    state = (await voice.graph.aget_state(config)).values
    order = next(m for m in state["messages"] if isinstance(m, HumanMessage))
    await voice.graph.aupdate_state(config, {"messages": [HumanMessage(
        draft, id=f"voice:{sid}:2:user", additional_kwargs=order.additional_kwargs,
    )]}, as_node="guardrails")
    await say(voice, "Tomé 250 mililitros", question, final, ordinal=2)
    assert len(bodies(voice.requests, "confirm")) == 1
    voice.planner.assert_not_awaited()
    voice.rag.assert_not_awaited()


@pytest.mark.parametrize(
    "language,yes,row,reply",
    [
        ("es", "Sí, confirmo", {"status": "recorded", "receipt_id": "r"}, "ya quedó guardado"),
        ("en", "Yes, save it", {"status": "recorded", "receipt_id": "r"}, "it's saved"),
        ("es", "Sí, confirmo", {"status": "failed", "code": "tool_timeout"}, "Aún no sé si"),
        ("en", "Yes, save it", {"status": "failed", "code": "tool_timeout"}, "I can't tell yet"),
        ("es", "Sí, confirmo", {"status": "failed", "code": "vita_capture_expired"},
         "No pude guardarlo"),
    ],
)
async def test_reply_after_yes_comes_from_the_receipt(
    voice, monkeypatch, language, yes, row, reply
):
    """Con el recibo en la mano Vita dijo que no podía confirmarlo: el modelo no lo decide."""
    voice.store.record.language = language
    question = await propose_water(voice)
    voice.pilot = {**voice.pilot, "ready": sha256(TOKEN.encode()).hexdigest()}
    voice.agent.responses = [AIMessage(content="No pude confirmar que se guardó. Repítelo.")]
    prompts = len(voice.agent.prompts)
    confirm = AsyncMock(return_value={"tool": "record_water", **row})
    monkeypatch.setattr("app.tools.vita_capture._confirm_one", confirm)
    spoken = await say(voice, "Tomé 250 mililitros", question, yes, ordinal=2)
    confirm.assert_awaited_once()
    assert reply in spoken and "Repítelo" not in spoken
    assert len(voice.agent.prompts) == prompts


async def test_uncertain_confirmation_is_repeated_with_the_same_proposal(monkeypatch):
    from app.tools import vita_capture

    sent = AsyncMock(side_effect=[
        (False, "tool_timeout"), (True, {"receiptId": "r", "entityType": "water"}),
    ])
    monkeypatch.setattr(vita_capture, "post_capture", sent)
    proposal = {"tool": "record_water", "token": TOKEN, "channel": "vita_voice", "turn_id": "t"}
    outcome = await vita_capture._confirm_one(OWNER, proposal, False)
    assert (outcome["status"], outcome["receipt_id"]) == ("recorded", "r")
    first, second = sent.await_args_list
    assert first == second


async def test_yes_before_the_summary_is_delivered_saves_nothing(voice):
    question = await propose_water(voice)
    await say(voice, "Tomé 250 mililitros", question, "Sí", ordinal=2)
    assert not bodies(voice.requests, "confirm")


async def test_unusual_value_still_needs_two_answers(voice):
    voice.back["unusual"] = True
    question = await propose_water(voice)
    voice.pilot = {**voice.pilot, "ready": sha256(TOKEN.encode()).hexdigest()}
    again = "Es un valor poco habitual. ¿Lo confirmas?"
    voice.agent.responses = [AIMessage(content=again)]
    await say(voice, "Tomé 250 mililitros", question, "Sí", ordinal=2)
    assert not bodies(voice.requests, "confirm")
    await say(voice, "Tomé 250 mililitros", question, "Sí", again, "Sí", ordinal=3)
    assert len(bodies(voice.requests, "confirm")) == 1


@pytest.mark.parametrize("answer", ["No", "Sí, pero eran 300", "Quizás", "Sí, abre mi plan"])
async def test_anything_else_is_not_a_confirmation(voice, answer):
    question = await propose_water(voice)
    voice.pilot = {**voice.pilot, "ready": sha256(TOKEN.encode()).hexdigest()}
    plan(voice, ("answer", ""))
    await say(voice, "Tomé 250 mililitros", question, answer, ordinal=2)
    assert not bodies(voice.requests, "confirm")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Sí", True), ("Sí, por favor", True), ("Yes, save it", True), ("That's right", True),
        ("Sí, abre mi plan", False), ("No", False), ("Sí, pero no", False), ("Vita", False),
        ("Guarda", False), ("Sí, 300", False), ("", False),
    ],
)
def test_bare_confirmation_is_stricter_than_the_rule(text, expected):
    assert bare_confirmation(text) is expected


def test_a_capture_is_never_a_destination():
    result = PilotPlan(steps=[{"type": "navigate", "target": "record_meal"}])
    assert [(s.type, s.target) for s in result.steps] == [("capture", "record_meal")]


def new_call(voice):
    """Otra llamada del mismo titular: mismo hilo y otra sesión firmada."""
    record = voice.store.record
    record.id = "22222222-2222-2222-2222-222222222222"
    voice.store.receipts.clear()
    voice.headers = {**voice.headers, "X-Vita-Session": sign_context(
        record.id, int(record.expires_at.timestamp()), SECRET)}


@pytest.mark.parametrize(
    "language,text",
    [("es", "Sí, confirmo"), ("es", "Hola"), ("en", "Yes, save it"), ("en", "Hello")],
)
async def test_new_call_does_not_resume_the_previous_proposal(voice, language, text):
    await propose_water(voice)
    new_call(voice)
    voice.store.record.language = language
    voice.pilot = {**voice.pilot, "ready": sha256(TOKEN.encode()).hexdigest()}
    voice.bound.reset_mock()
    voice.agent.responses = [AIMessage(content="¿En qué te ayudo?")]
    plan(voice, ("answer", ""))
    await say(voice, text)
    offered = {name for call in voice.bound.call_args_list for name in call.args[0]}
    assert "confirm_capture" not in offered
    assert not bodies(voice.requests, "confirm")


@pytest.mark.parametrize(
    "before,now,kept",
    [("a", "a", 1), ("a", "b", 0), ("a", None, 0), (None, "a", 0), (None, None, 1)],
)
def test_a_proposal_belongs_to_its_call(before, now, kept):
    def person(session):
        extra = {"voice_session_id": session} if session else {}
        return HumanMessage(content="x", additional_kwargs=extra)

    proposal = ToolMessage(
        content="{}", tool_call_id="w", name="record_water",
        artifact={"kind": PENDING_ARTIFACT,
                  "proposals": [{"turn_id": "t", "expires_at": _expires()}]},
    )
    history = [person(before), proposal]
    assert len(previous_turn_proposals([*history, person(now)], 2)) == kept
    assert has_pending_proposals({"messages": history}, now) is bool(kept)
    assert other_call_proposal([*history, person(now)], now) is not bool(kept)


async def test_new_call_tells_the_model_to_drop_the_previous_question(voice):
    await propose_water(voice)
    assert OTHER_CALL_POLICY not in str(voice.agent.prompts)
    new_call(voice)
    plan(voice, ("answer", ""))
    voice.agent.responses = [AIMessage(content="Hola, ¿en qué te ayudo?")]
    await say(voice, "Hola, cuéntame algo")
    assert OTHER_CALL_POLICY in str(voice.agent.prompts[-1])


@pytest.mark.parametrize(
    "language,text,code,reply",
    [
        ("es", "Tomé 250 mililitros", "VITA_CAPTURE_ENROLLMENT_UNAVAILABLE",
         "No pude guardarlo porque aún no tienes un programa activo"),
        ("en", "I drank 250 milliliters", "VITA_CAPTURE_ENROLLMENT_UNAVAILABLE",
         "I couldn't save it because you don't have an active program yet"),
        ("es", "Tomé 250 mililitros", "", "No guardé nada"),
    ],
)
async def test_rejected_proposal_never_asks_to_confirm(voice, language, text, code, reply):
    voice.store.record.language = language
    voice.back["propose"] = AsyncMock(return_value=httpx.Response(404, json={"detail": code}))
    voice.agent.responses = [AIMessage(content="¿Confirmas que registre 250 ml de agua?")]
    plan(voice, ("record_water", "250"))
    spoken = await say(voice, text)
    assert reply in spoken and "onfirm" not in spoken
    assert not published(voice) and not voice.agent.prompts


@pytest.mark.parametrize("lost", [
    (204, None), (409, {"status": 409, "detail": "VITA_PILOT_SESSION_LOST"}),
])
async def test_order_continues_when_the_app_reopens_the_session(voice, monkeypatch, lost):
    """Sesión caducada o ilegible: la orden navega sin que la persona la repita."""
    from app.vita import pilot

    reads = []

    async def post_back(path, user_id, body, timeout):
        reads.append(path)
        if len(reads) == 1:
            return lost
        return 200, {"screen": "home", "revision": 1, "planVersion": 1}

    monkeypatch.setattr(pilot, "_post", post_back)
    monkeypatch.setattr(pilot, "REOPEN_WAIT", 0)
    monkeypatch.setattr(vita_voice, "pilot_context", pilot.pilot_context)
    plan(voice, ("wellness-plan", ""))
    assert "Voy a abrir esa pantalla." in await say(voice, "Llévame a mi plan")
    assert published(voice) == [[{"type": "navigate", "destination": "wellness-plan"}]]
    # Pérdida, única relectura y la lectura habitual antes de publicar.
    assert reads == ["pilot/context"] * 3
