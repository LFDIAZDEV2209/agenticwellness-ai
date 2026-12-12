"""Ruta rápida real con tools y cliente HTTP. BACK y el proveedor LLM son simulados."""

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.graph.graph import build_graph
from app.safety.vita_delivery import classify_output, safety_reason
from app.tools.registry import TOOLS_BY_NAME
from app.vita.routing import capability_scope
from tests.fakes import RecordingFakeModel
from tests.test_motor_delivery import PORTIONS
from tests.test_vita_contract import backend, envelope  # noqa: F401


@pytest.mark.parametrize(
    "question,expected",
    [
        (
            "¿Cuál es mi plan nutricional de hoy?",
            "Hoy tienes 2060 kcal y 123 g de proteína. Para el desayuno, "
            "yogur griego 175 g y pan integral 70 g. En el almuerzo, res magra 110 g.",
        ),
        (
            "¿Qué me toca comer en el desayuno?",
            "Tu primera opción combina yogur griego (175 g) y pan integral, 70 g.",
        ),
        ("¿Qué me toca comer en el almuerzo?", "Para el almuerzo tienes 110 g de res magra."),
        ("¿Qué ejercicio tengo hoy?", "Hoy te toca Movilidad. Son 17 minutos en total."),
        ("¿Cuál es mi racha?", "Tu racha actual es de 0 días."),
        ("¿Qué me toca en el desayuno?", "Yogur griego natural: 175 g"),
        (
            "¿Cómo va mi progreso?",
            "¡Ya vas por el día 41! Tienes 4.025 puntos y estás en el nivel 4. "
            "En tu último registro la adherencia fue del 85 %. Tu racha es de 0 días.",
        ),
        ("What is my nutrition plan today?", "2060 kcal"),
        ("What do I have for my breakfast today?", "Greek yogurt: 175 g"),
        ("How is my progress?", "streak is 0 days"),
        ("Cámbiame la meta a 1500 calorías", "No puedo cambiar tu meta"),
        ("Change my target to 1500 calories", "can't change"),
    ],
)
async def test_prepared_motor_response(backend, question, expected):  # noqa: F811
    install, requests = backend
    change = "1500" in question
    scope = capability_scope(question) if not change else "nutrition"
    assert scope in ("nutrition", "progress", "exercise")
    name = f"get_my_{scope}"
    source = "Motor365"
    data = {**PORTIONS, "meals": [dict(PORTIONS["meals"][0], id="breakfast")]}
    data["meals"] += [
        {
            "id": "lunch",
            "options": [
                {"items": [{"name": {"es": "Res magra", "en": "Lean beef"}, "grams": 110}]}
            ],
        }
    ]
    if scope == "exercise":
        data = {"exercise": {"name": {"es": "Movilidad"}, "minutes": 17}}
    if scope == "progress":
        source = "Motor365 + device metrics"
        data = {
            "motor365": {
                "day": 41,
                "streak": 0,
                "todayLocalDate": "2026-12-12",
                "rewards": {"balance": 4025, "level": 4},
                "checkIns": [{"date": "2026-12-11", "adherence": 0.85, "completedExercise": False}],
            }
        }
    install(envelope(data=data, actions=[], sources=[{"capability": scope, "caseUse": source}]))
    model = RecordingFakeModel(responses=[AIMessage(content="1500 kcal" if change else expected)])
    graph = build_graph(
        model=model, tools=[TOOLS_BY_NAME[name]], prepare_tools=[name], checkpointer=MemorySaver()
    )
    result = await graph.ainvoke(
        {"input": question},
        config={
            "configurable": {
                "thread_id": "test::fast",
                "user_id": "test",
                "vita_safety": True,
                "message_channel": "text",
            }
        },
    )
    messages = result["messages"]
    answer = messages[-1]
    assert expected in answer.content
    assert "1500" not in answer.content
    if change:
        assert not model.prompts
        assert safety_reason(answer) == "plan_change" and not requests
        return
    assert len(model.prompts) == 1 and answer.content == expected
    payload = next(
        json.loads(m.content)["data"] for m in model.prompts[0] if isinstance(m, ToolMessage)
    )
    if scope == "progress":
        assert payload["motor365"]["latestCheckIn"]["adherencePercent"] == 85
        for false in [
            "Tienes 4000 puntos",
            "Nivel 5",
            "Tu adherencia es del 90 %",
            "Tu racha es de 5 días",
        ]:
            assert classify_output(false, turn=messages[:-1]) == "unverified_activity"
    if "almuerzo" in question:
        assert payload["meals"][0]["id"] == "lunch"
    assert len(requests) == 1 and requests[0].url.params["scope"] == scope
    assert messages[1].additional_kwargs["vita_prepared"]
    assert messages[1].tool_calls[0]["id"] == messages[2].tool_call_id
    assert isinstance(messages[2], ToolMessage)
    compact = [messages[0], messages[2]]
    assert classify_output(answer.content, turn=compact) is None
    assert classify_output("1800 kcal", turn=compact) == "engine_decision"
    if scope == "nutrition":
        assert classify_output("2060 kcal", turn=compact) is None
        another = [messages[0].model_copy(update={"id": "different-turn"}), messages[2]]
        assert classify_output("2060 kcal", turn=another) == "engine_decision"
        compact[1] = messages[2].model_copy(update={"additional_kwargs": {}})
        assert classify_output("2060 kcal", turn=compact) == "engine_decision"


@pytest.mark.parametrize("kcal", [2060, 1800])
async def test_generated_answer_uses_only_prepared_evidence(backend, kcal):  # noqa: F811
    install, requests = backend
    question = "¿Qué incluye mi plan nutricional?"
    scope = capability_scope(question, unambiguous=True)
    assert scope == "nutrition"
    install(
        envelope(data=PORTIONS, actions=[], sources=[{"capability": scope, "caseUse": "Motor365"}])
    )
    name = "get_my_nutrition"
    answer = f"Tu plan incluye {kcal} kcal."
    model = RecordingFakeModel(responses=[AIMessage(content=answer)])
    graph = build_graph(
        model=model, tools=[TOOLS_BY_NAME[name]], prepare_tools=[name], checkpointer=MemorySaver()
    )
    result = await graph.ainvoke(
        {"input": question},
        config={
            "configurable": {
                "thread_id": "test::generated",
                "user_id": "test",
                "vita_safety": True,
                "message_channel": "text",
            }
        },
    )
    assert len(requests) == 1
    assert len(model.prompts) == (1 if kcal == 2060 else 2)
    response = result["messages"][-1]
    if kcal == 2060:
        assert response.content == answer
    else:
        assert safety_reason(response) == "engine_decision" and "1800" not in response.content
