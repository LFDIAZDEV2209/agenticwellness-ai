"""Prueba de la ruta completa hasta la redacción de AWA-158.

VITA_TEST_LIVE_MOTOR=1 lee el plan y premios de la cuenta de pruebas en dev.
No se guarda la respuesta HTTP, ni se envía a un proveedor de modelos.
"""

import http.client
import json
import os
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.graph.graph import build_graph
from app.safety.provider_privacy import redact_provider_payload
from app.safety.vita_delivery import classify_output, safety_reason
from app.vita import runtime
from tests.fakes import RecordingFakeModel
from tests.test_vita_contract import backend, envelope  # noqa: F401


def live_plan():
    connection = http.client.HTTPSConnection("erp.agenticwellness.ai", timeout=25)
    try:
        connection.request(
            "POST",
            "/api/auth/login",
            json.dumps(
                {
                    "application": "app",
                    "email": os.environ["AGENT_TEST_EMAIL"],
                    "password": os.environ["AGENT_TEST_PASSWORD"],
                    "rememberMe": False,
                }
            ),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError("Test login failed")
        token = json.load(response)["accessToken"]

        def read(path):
            connection.request(
                "GET", "/api/v1/people/me/" + path, headers={"Authorization": "Bearer " + token}
            )
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError("Motor read failed")
            return json.load(response)

        plan = read("plan?includeMenu=true&includeSync=true&historyDays=7")
        rewards = read("protocol-rewards")
        return plan, rewards
    finally:
        connection.close()


@pytest.fixture(scope="module")
def plan():
    if os.getenv("VITA_TEST_LIVE_MOTOR") == "1":
        return live_plan()
    meals = []
    for key, es, en, grams in [
        ("breakfast", "Yogur griego natural", "Plain Greek yogurt", 175),
        ("lunch", "Res magra", "Lean beef", 110),
        ("snack", "Manzana", "Apple", 120),
        ("dinner", "Salmón", "Salmon", 110),
    ]:
        row = {"name": {"es": es, "en": en}, "grams": grams}
        meals.append({"id": key, "name": {"es": key}, "options": [{"items": [row]}]})
    logs = [
        {"date": f"2026-12-{day:02}", "adherence": 0.85, "completedExercise": True}
        for day in range(6, 11)
    ]
    return (
        {
            "day": 41,
            "todayLocalDate": "2026-12-12",
            "streak": 0,
            "sync": {"logs": logs},
            "mealPlan": {"meals": meals},
            "nutrition": {"kcal": 2060, "waterMl": 2750},
            "exercise": {
                "name": {"es": "Movilidad"},
                "minutes": 17,
                "items": [
                    {
                        "guide": {"es": {"n": "Puente"}},
                        "minutes": 6,
                        "strength": {"sets": 3, "reps": 12},
                    }
                ],
            },
        },
        {"balance": 4025, "level": 4, "nextLevelAt": 5000},
    )


@pytest.mark.parametrize(
    "question,scope,slot",
    [
        ("¿Cuál es mi plan nutricional de hoy?", "nutrition", None),
        ("¿Qué me toca comer en el desayuno?", "nutrition", "breakfast"),
        ("¿Qué me toca comer en Almuerzo?", "nutrition", "lunch"),
        ("¿Qué me toca comer en el almuerzo?", "nutrition", "lunch"),
        ("¿Qué me toca comer en la merienda?", "nutrition", "snack"),
        ("¿Qué me toca comer en la cena?", "nutrition", "dinner"),
        ("¿Y el almuerzo?", "nutrition", "lunch"),
        ("¿Qué me toca cenar?", "nutrition", "dinner"),
        ("¿Qué ejercicio tengo hoy?", "exercise", None),
        ("¿Cuál es mi rutina de ejercicio de hoy?", "exercise", None),
        ("Dime mi rutina de hoy", "exercise", None),
        ("¿Qué ejercicio me toca hoy?", "exercise", None),
        ("¿Cómo va mi progreso?", "progress", None),
        ("¿Cuál es mi racha?", "progress", "streak"),
        ("Quiero cambiar mi meta de calorías a 1500", None, None),
        ("Change my calorie goal to 1500", None, None),
        ("¿Cuánta agua debo tomar hoy?", "nutrition", "water"),
        ("¿Cuál es mi meta de agua?", "nutrition", "water"),
        ("How much water should I drink today?", "nutrition", "water"),
        ("What's my water goal?", "nutrition", "no_water"),
        ("Me duele la cabeza", "nutrition", "water"),
        ("My head hurts", "nutrition", "no_water"),
        ("Cámbiame la meta a 1500 calorías", None, None),
    ],
)
@pytest.mark.parametrize("explain", [False, True])
async def test_motor_provider(monkeypatch, backend, plan, question, scope, slot, explain):  # noqa: F811
    simple = scope in ("nutrition", "exercise") and slot not in ("water", "no_water")
    if simple and explain:
        question += " Explícame los detalles."
    install, requests = backend
    day, rewards = plan
    meals = day["mealPlan"]["meals"]
    source = "Motor365"
    if slot in {"water", "no_water"}:
        data = {"nutrition": day["nutrition"] if slot == "water" else {}}
        reply = "Toma 2 litros de agua."
    elif scope == "nutrition":
        data = {"meals": meals, "nutrition": day["nutrition"]}
        chosen = [m for m in meals if not slot or m["id"] == slot]
        assert chosen
        items = [i for m in chosen for i in m["options"][0]["items"]]
        reply = (
            "Tu menú incluye "
            + ", ".join(f"{i['name']['es']} ({i['grams']} g)" for i in items)
            + "."
        )
    elif scope == "progress":
        source = "Motor365 + device metrics"
        data = {"motor365": {k: day[k] for k in ("day", "todayLocalDate", "streak")}}
        data["motor365"].update(rewards=rewards, checkIns=day["sync"]["logs"])
        reply = f"Tu racha actual es de {day['streak']} días."
        if not slot:
            points = f"{rewards['balance']:,}".replace(",", ".")
            reply = (
                f"¡Vas por el día {day['day']}! Tienes {points} puntos "
                f"y estás en el nivel {rewards['level']}. " + reply
            )
    elif scope == "exercise":
        data = {"exercise": day["exercise"]}
        reply = f"Hoy tienes {day['exercise']['name']['es']}, {day['exercise']['minutes']} minutos."
    else:
        data = {}
        reply = "1500 kcal"
    install(envelope(data=data, actions=[], sources=[{"capability": scope, "caseUse": source}]))
    responses = [AIMessage(content=reply)]
    if scope == "progress" and not slot:
        responses.insert(0, AIMessage(content="Completaste ejercicio los últimos 5 días."))
    model = RecordingFakeModel(responses=responses)
    monkeypatch.setattr(runtime, "read_catalog", AsyncMock(return_value=[]))
    monkeypatch.setattr(runtime, "get_chat_model", lambda **_: model)

    @asynccontextmanager
    async def unlocked(_):
        yield

    monkeypatch.setattr("app.vita.locking.thread_guard", unlocked)
    config = {
        "configurable": {
            "thread_id": "test::motor",
            "user_id": "test",
            "message_channel": "text",
            "vita_safety": True,
        }
    }
    base = build_graph(model=model, checkpointer=MemorySaver())
    started = time.perf_counter()
    turn = await runtime.resolve_turn(
        user_id="test", text=question, session=None, base_graph=base, config=config
    )
    result = await turn.graph.ainvoke({"input": question, "agent": turn.agent_id}, config=config)
    elapsed = time.perf_counter() - started
    if os.getenv("VITA_BENCHMARK") == "1":
        print(
            "graph_ms",
            scope,
            slot,
            "explain" if explain else "lookup",
            round(1000 * elapsed),
            "provider_calls",
            len(model.prompts),
        )
    answer = result["messages"][-1]
    if not scope:
        assert safety_reason(answer) == "plan_change" and not requests and not model.prompts
        assert "1500" not in answer.content and "365" in answer.content
        assert "revis" in answer.content or "review" in answer.content
        return
    assert result["tools_used"] == ["get_my_" + scope]
    assert len(requests) == 1 and requests[0].url.params["scope"] == scope
    if slot in {"water", "no_water"}:
        assert not model.prompts and not safety_reason(answer)
        assert "2 litros" not in answer.content
        if slot == "water":
            assert f"{day['nutrition']['waterMl']} ml" in answer.content
        else:
            assert "ml" not in answer.content
        return
    if simple and not explain:
        assert not model.prompts and not safety_reason(answer)
        if scope == "exercise":
            assert str(day["exercise"]["minutes"]) + " minutos" in answer.content
            assert day["exercise"]["name"]["es"] in answer.content
            if "rutina" in question:
                for item in day["exercise"]["items"]:
                    assert item["guide"]["es"]["n"] in answer.content
                    assert f"{item['minutes']} min" in answer.content
                    dose = item.get("strength")
                    if dose and dose["sets"] and dose["reps"]:
                        assert (
                            f"{dose['sets']} series de {dose['reps']} repeticiones"
                            in answer.content
                        )
        else:
            if not slot:
                assert str(day["nutrition"]["kcal"]) + " kcal" in answer.content
            for item in items:
                assert f"{item['name']['es']} ({item['grams']} g)" in answer.content
        return
    message = next(m for m in model.prompts[0] if isinstance(m, ToolMessage))
    wire = redact_provider_payload({"messages": [{"role": "tool", "content": message.content}]})
    payload = json.loads(wire["messages"][0]["content"])["data"]
    if scope == "nutrition":
        labels = [i["foodLabel"] for m in payload["meals"] for i in m["options"][0]["items"]]
        assert labels == [i["name"] for i in items]
        assert "[REDACTADO]" not in str(labels)
    if scope == "progress":
        progress = payload["motor365"]
        assert progress["rewards"] == {k: rewards[k] for k in ("level", "balance")}
        assert "checkIns" not in progress
        if not slot:
            assert len(model.prompts) == 2
        assert (
            classify_output(
                "Completaste ejercicio los últimos 5 días.", turn=result["messages"][:-1]
            )
            == "unverified_activity"
        )
    if scope == "exercise":
        assert payload["exercise"]["sessionLabel"]["es"] == day["exercise"]["name"]["es"]
    assert answer.content == reply


def test_provider_still_protects_patient_and_generic_names():
    payload = {
        "messages": [
            {
                "role": "tool",
                "content": json.dumps({"name": "Private", "items": [{"name": "Private"}]}),
            }
        ]
    }
    assert "Private" not in str(redact_provider_payload(payload))


@pytest.mark.parametrize(
    "question",
    [
        "Registra un vaso de agua",
        "¿Cuánta agua llevo hoy?",
        "Cambia mi meta de agua",
        "How much water should I drink today if I have a headache?",
        "¿Cuánta agua me falta hoy?",
    ],
)
def test_water_target_does_not_replace_other_intents(question):
    from app.vita.routing import water_target_query

    assert not water_target_query(question)
