"""Contrato SSE del planificador usando el SDK real sin tráfico de red."""

import json

import httpx
import pytest
from anthropic import AsyncAnthropic
from langchain_core.callbacks import BaseCallbackHandler

from app.llm.private_models import PrivateChatAnthropic
from app.voice import client_ui


class Usage(BaseCallbackHandler):
    def __init__(self):
        self.messages = []

    def on_llm_end(self, response, **kwargs):
        self.messages.append(response.generations[0][0].message)


def sse(fragments, reason):
    def event(kind, **fields):
        data = json.dumps({"type": kind, **fields})
        return f"event: {kind}\ndata: {data}\n\n"

    usage = dict(input_tokens=23, output_tokens=15, cache_read_input_tokens=4096)
    yield event(
        "message_start",
        message=dict(
            id="msg_fixture",
            model="claude-haiku-5-5",
            type="message",
            role="assistant",
            content=[],
            usage=usage,
            stop_reason=None,
            stop_sequence=None,
        ),
    )
    yield event("content_block_start", index=0, content_block={"type": "text", "text": ""})
    for fragment in fragments:
        yield event("content_block_delta", index=0, delta={"type": "text_delta", "text": fragment})
    yield event("content_block_stop", index=0)
    if reason:
        yield event(
            "message_delta", delta=dict(stop_reason=reason, stop_sequence=None), usage=usage
        )
        yield event("message_stop")


@pytest.fixture
async def wire(monkeypatch):
    sent, answers, usage = [], [], Usage()

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(sse(*answers.pop(0))).encode(),
        )

    model = PrivateChatAnthropic(
        model="claude-haiku-5-5",
        api_key="fixture",
        max_tokens=512,
        temperature=None,
        callbacks=[usage],
        thinking={"type": "adaptive"},
        output_config={"effort": "low"},
        streaming=True,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        model.__dict__["_async_client"] = AsyncAnthropic(api_key="fixture", http_client=http)
        monkeypatch.setattr(client_ui, "get_chat_model", lambda **kwargs: model)
        yield sent, answers, usage


@pytest.mark.asyncio
async def test_stable_prefix_and_stream_receipts(wire):
    sent, answers, usage = wire
    for text in ("Abre inicio", "Take me home"):
        answers.append((['{"steps":[{"op":"ho', 'me"}', "]}"], "end_turn"))
        result = await client_ui.plan_order(text, "", [])
        assert result["plan"] == [("navigate", "home")]
    a, b = sent
    assert a["system"] == b["system"] and a["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert a["output_config"] == b["output_config"] and a["output_config"]["effort"] == "low"
    assert a["thinking"] == {"type": "adaptive"} and a["stream"] and a["max_tokens"] == 512
    assert "temperature" not in a and "top_p" not in a
    assert json.loads(a["messages"][0]["content"]) == {
        "orden": "Abre inicio",
        "pantalla": "",
        "vista_no_confiable": {"controls": [], "restricciones": []},
        "gestos": [],
    }
    assert len(usage.messages) == 2
    for message in usage.messages:
        assert message.response_metadata["stop_reason"] == "end_turn"
        assert message.usage_metadata["input_token_details"]["cache_read"] == 4096


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["max_tokens", "refusal", None])
async def test_never_dispatch_partial_even_if_first_step_is_complete(wire, reason):
    sent, answers, _ = wire
    answers.append((['{"steps":[{"op":"home"}', "]}"], reason))
    with pytest.raises(ValueError, match=r"truncated_plan|incomplete_plan"):
        await client_ui.plan_order("Abre inicio", "", [])
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_stream_keeps_real_alias_and_omits_untrusted_nodes(wire):
    sent, answers, _ = wire
    nodes = [
        dict(ref="ignored", name="untrusted", risk="free", dataOnly=True),
        dict(ref="actual", name="Ver pendientes", risk="free", role="button", value="private"),
    ]
    history = [({"action": "observe"}, {"view": {"nodes": nodes}})]
    answers.append((['{"steps":[{"op":"tap","ref":"r2","value":""}]}'], "end_turn"))
    result = await client_ui.plan_order("Ver pendientes", "home", history)
    assert result["choice"] == {"action": "tap", "ref": "actual"}
    assert sent[0]["max_tokens"] == 512
    content = sent[0]["messages"][0]["content"]
    assert "private" not in content and "untrusted" not in content
    assert json.loads(content)["vista_no_confiable"]["controls"] == [
        {"ref": "r2", "role": "button", "risk": "free", "label": "Ver pendientes"}
    ]


@pytest.mark.asyncio
async def test_invalid_tail_discards_first_step_and_hides_provider_text(wire):
    _, answers, _ = wire
    answers.append((['{"steps":[{"op":"home"}', ',{"op":"secret-fixture"}]}'], "end_turn"))
    with pytest.raises(ValueError, match=r"^invalid_plan$") as exc:
        await client_ui.plan_order("Abre inicio", "", [])
    assert "secret-fixture" not in str(exc.value)
