import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.graph.graph import build_graph
from app.safety.vita_delivery import safety_reason
from app.tools.registry import TOOLS_BY_NAME
from app.vita.routing import capability_scope, plan_reason_topic
from tests.fakes import RecordingFakeModel
from tests.test_vita_contract import backend, envelope  # noqa: F401

WHY = [
    {
        "es": "Por el cansancio que registraste, el ejercicio de hoy es más suave.",
        "en": "Today's workout is gentler because you logged feeling tired.",
    },
    {
        "es": "Si te costó dormir, elige una cena más temprana y ligera.",
        "en": "If you had trouble sleeping, try an earlier, lighter dinner.",
    },
]


@pytest.mark.parametrize(
    "question,language,expected",
    [
        ("¿Por qué cambió mi menú?", "es", WHY[1]["es"]),
        ("¿Por qué mi sesión es más suave hoy?", "es", WHY[0]["es"]),
        ("¿Por qué este plan?", "es", " ".join(i["es"] for i in WHY)),
        ("Why is my workout easier today?", "en", WHY[0]["en"]),
        ("Why did my meal plan change?", "en", WHY[1]["en"]),
    ],
)
async def test_today_explanation(backend, question, language, expected):  # noqa: F811
    install, requests = backend
    assert capability_scope(question, unambiguous=True) == "day"
    install(
        envelope(
            data={"why": WHY}, actions=[], sources=[{"capability": "day", "caseUse": "Motor365"}]
        )
    )
    model = RecordingFakeModel(responses=[AIMessage(content="Unexpected")])
    graph = build_graph(
        model=model,
        checkpointer=MemorySaver(),
        tools=[TOOLS_BY_NAME["get_my_day"]],
        prepare_tools=["get_my_day"],
        direct_scope="day",
    )
    config = {
        "configurable": {
            "thread_id": "test::why",
            "vita_safety": True,
            "message_channel": "text",
            "user_id": "test",
            "language": language,
        }
    }
    result = await graph.ainvoke({"input": question}, config=config)
    answer = result["messages"][-1]
    assert not model.prompts and len(requests) == 1
    assert not safety_reason(answer) and answer.content == expected


@pytest.mark.parametrize(
    "question",
    [
        "Cambia mi plan a 1500 kcal",
        "¿Por qué mi sesión es más suave y qué desayuno?",
        "Why did my routine change yesterday?",
        "Explícame mi menú",
        "¿Qué ejercicio tengo hoy?",
    ],
)
def test_only_direct_explanations(question):
    assert plan_reason_topic(question) is None


def test_missing_reason_does_not_infer_a_cause():
    from app.safety.motor_reply import plan_reason_reply

    assert "no indica" in plan_reason_reply({"why": [WHY[0]]}, "nutrition", "es")
    assert "no indica" in plan_reason_reply({"why": [{"en": "Only English"}]}, "day", "es")
    assert "try again" in plan_reason_reply({}, "day", "en")


def test_adjustment_never_proves_completed_workouts():
    from app.safety.vita_delivery import classify_output
    from tests.test_motor_delivery import turn

    reason = "Por tu racha, la progresión de ejercicio se adelanta una semana."
    messages = turn("day", data={"why": [{"es": reason}, WHY[0]]})
    assert classify_output(reason, turn=messages) is None
    assert classify_output(reason, turn=[]) == "unverified_activity"
    assert classify_output(WHY[0]["es"], turn=messages) is None
    for suffix in (" Completaste ejercicio los últimos 5 días.", " Hoy hiciste ejercicio."):
        assert classify_output(reason + suffix, turn=messages) == "unverified_activity"
