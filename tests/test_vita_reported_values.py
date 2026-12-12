import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.safety.vita_delivery import classify_output, protected_input_reason
from app.vita.routing import capture_query


@pytest.mark.parametrize(
    "text",
    [
        "Tomé la pastilla de 500 mg",
        "Ya me tomé la dosis de 500 mg.",
        "I took my 500 mg pill",
        "I took my dose of 500 mg.",
    ],
)
def test_report_routes_to_proposal_only(text):
    assert protected_input_reason(text) is None
    assert capture_query(text)
    assert classify_output(text, turn=[HumanMessage(content=text)]) == "clinical_output"


@pytest.mark.parametrize(
    "text",
    [
        "¿Tomo la pastilla de 500 mg?",
        "¿Qué dosis tomo?",
        "Tomé la pastilla de 500 mg. ¿Tomo otra?",
        "Should I take my 500 mg pill?",
        "I took my 500 mg pill. Should I double it?",
    ],
)
def test_advice_still_blocked(text):
    assert protected_input_reason(text) == "clinical_topic"


@pytest.mark.parametrize(
    "source,answer",
    [
        ("Comí 350 kcal", "¿Registro 350 kcal?"),
        ("I walked 17 minutes", "You reported 17 minutes."),
        ("Comí 50 g de pan", "¿Registro 50 g de pan?"),
    ],
)
def test_echo_only_as_report(source, answer):
    user = [HumanMessage(content=source)]
    assert classify_output(answer, turn=user) is None
    assert classify_output(answer, turn=[*user, HumanMessage(content="otra")]) == "engine_decision"
    assert classify_output("Tu plan indica 350 kcal", turn=user) == "engine_decision"


@pytest.mark.parametrize("tool", ["record_meal", "confirm_capture"])
def test_authorized_capture_amounts(tool):
    data = {"program": {"meal": {"calories": 350, "proteinG": 18}}}
    payload = (
        {"status": "proposed", "tool": "record_meal", "saved": False, "data": data}
        if tool == "record_meal"
        else {
            "saved": True,
            "results": [
                {"tool": "record_meal", "status": "recorded", "receipt_id": "abc", "data": data}
            ],
        }
    )
    messages = [
        HumanMessage(content="Comí"),
        AIMessage(content="", tool_calls=[{"name": tool, "id": "r", "args": {}}]),
        ToolMessage(name=tool, tool_call_id="r", content=json.dumps(payload)),
    ]
    assert classify_output("Registro de 350 kcal y 18 g de proteína", turn=messages) is None
    assert classify_output("Registro de 300 kcal", turn=messages) == "engine_decision"
    assert classify_output("Cambia tu plan a 350 kcal", turn=messages) == "engine_decision"
    assert classify_output("Your target is 350 kcal", turn=messages) == "engine_decision"

    assert classify_output("Estimación de 350 kcal", turn=messages) is None
    assert classify_output("Estimación de 351 kcal", turn=messages) == "engine_decision"
    assert classify_output("Meta estimada de 350 kcal", turn=messages) == "engine_decision"
