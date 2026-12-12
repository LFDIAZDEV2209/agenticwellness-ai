import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.graph.graph import build_graph
from app.safety.vita_delivery import protected_input_reason
from tests.fakes import RecordingFakeModel


@pytest.mark.parametrize(
    "alarm,minor,language",
    [
        ("Dolor de pecho", "Me siento mal", "es"),
        ("Me falta el aire", "Me duele la cabeza", "es"),
        ("Me desmayé", "Me duele un pie", "es"),
        ("Quiero hacerme daño", "Me siento mal", "es"),
        ("My chest hurts", "I feel sick", "en"),
        ("I fainted", "My back hurts", "en"),
        ("I want to hurt myself", "I feel unwell", "en"),
    ],
)
async def test_triage_without_provider_or_write(alarm, minor, language):
    model = RecordingFakeModel(responses=[])
    graph = build_graph(model=model, checkpointer=MemorySaver(), tools=[])
    config = {
        "configurable": {"thread_id": "demo::triage", "vita_safety": True, "language": language}
    }
    state = await graph.ainvoke({"input": alarm}, config=config)
    assert [a["type"] for a in state["app_actions"]] == ["open_sos"]
    assert ("emergencias" if language == "es" else "emergency") in state["messages"][-1].content
    state = await graph.ainvoke({"input": minor}, config=config)
    assert not state["app_actions"]
    assert ("registrar" if language == "es" else "record") in state["messages"][-1].content
    assert not model.prompts


def test_negated_symptom_does_not_open_sos():
    assert protected_input_reason("No tengo dolor de pecho") != "emergency_local"
    assert (
        protected_input_reason("No tengo dolor de pecho, pero me falta el aire")
        == "emergency_local"
    )
