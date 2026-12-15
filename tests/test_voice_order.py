from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.voice import client_ui
from app.voice.order import Order, Step, validated


def decision(*ops):
    return Order(steps=[Step(op=op, ref="", value=value) for op, value in ops])


def test_compound():
    result = validated(decision(("record_water", "500"), ("wellness-exercise", "")), "", {})
    assert result["tools"] == {"record_water": {"amount_ml": 500}}
    assert result["plan"] == [("capture", "record_water"), ("navigate", "wellness-exercise")]
    assert result["intent"] == "compound"
    with pytest.raises(ValueError):
        validated(decision(("external", "")), "", {})
    with pytest.raises(ValidationError):
        Step.model_validate({"op": "tap", "ref": "a", "value": "", "extra": True})


@pytest.mark.asyncio
async def test_one_call(monkeypatch):
    model = MagicMock()
    request = AsyncMock(return_value=Order(steps=[Step(op="scroll", ref="r1", value="down")]))
    model.with_structured_output.return_value.ainvoke = request
    monkeypatch.setattr(client_ui, "get_chat_model", lambda **kwargs: model)
    view = {"nodes": [{"risk": "free", "ref": "r1", "role": "scroll"}]}
    history = [({"action": "observe"}, {"view": view, "status": "observed", "remaining": 12})]
    result = await client_ui.plan_order("baja", "home", history)
    assert result["choice"] == {"action": "scroll", "ref": "r1", "value": "down"}
    request.assert_awaited_once()
    view["nodes"][0]["dataOnly"] = True
    assert (await client_ui.plan_order("baja", "home", history))["intent"] == "blocked"
    request.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        await client_ui.plan_order("baja", "home", history)


def test_wire(monkeypatch):
    from app.core.config import get_settings
    from app.llm.factory import get_chat_model

    monkeypatch.setattr(get_settings(), "anthropic_api_key", "fixture")
    model = get_chat_model(provider="anthropic", model="claude-haiku-5-5", temperature=0.8)
    body = model._get_request_payload("hola")
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "low"
    assert not {"temperature", "top_p", "budget_tokens"}.intersection(body)
    model.with_structured_output(Order, method="json_schema")
