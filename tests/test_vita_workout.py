import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.graph.graph import build_graph
from app.tools.registry import TOOLS_BY_NAME
from app.vita.workout import guide
from tests.fakes import RecordingFakeModel
from tests.test_vita_contract import backend, envelope  # noqa: F401


def session():
    return {
        "day": 41,
        "exercise": {
            "items": [
                {
                    "id": key,
                    "minutes": 2,
                    "guide": {
                        "es": {"n": key, "s": ["De pie.", "Respira."]},
                        "en": {"n": key, "s": ["Stand.", "Breathe."]},
                    },
                }
                for key in ["A", "B"]
            ]
        },
    }


@pytest.mark.parametrize("channel", ["text", "voice"])
async def test_guide_session(backend, channel):  # noqa: F811
    install, requests = backend
    install(
        envelope(
            data=session(), actions=[], sources=[{"capability": "exercise", "caseUse": "Motor365"}]
        )
    )
    model = RecordingFakeModel(responses=[])
    name = "get_my_exercise"
    graph = build_graph(
        model=model, tools=[TOOLS_BY_NAME[name]], prepare_tools=[name], checkpointer=MemorySaver()
    )
    config = {
        "configurable": {
            "thread_id": "test::guide",
            "user_id": "test",
            "vita_safety": True,
            "language": "es",
            "message_channel": channel,
        }
    }
    for utterance, expected in [
        ("Guíame en mi ejercicio", "Paso 1"),
        ("Técnica", "Respira"),
        ("Tiempo", "2 minutos"),
        ("Pausa", "pausa"),
        ("Siguiente", "pausa"),
        ("Continuar", "Paso 1"),
        ("Siguiente", "Paso 2"),
        ("Siguiente", "Fin de la guía"),
    ]:
        result = await graph.ainvoke({"input": utterance}, config=config)
        assert expected in result["messages"][-1].content
        if result["workout"]:
            assert result["app_actions"] == [
                {"type": "guided_workout", "ref": result["workout"]["ref"]}
            ]
    assert not result["workout"] and not model.prompts
    assert len(requests) == 8 and all(r.method == "GET" for r in requests)


def test_guide_ref_changes_with_plan_or_owner():
    answer, state = guide("start", None, session(), "en", "one")
    assert "Step 1" in answer
    assert guide("next", state, session(), "en", "two")[1] is None
    assert guide("next", state, {**session(), "day": 42}, "en", "one")[1] is None
