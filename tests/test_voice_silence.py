"""El proveedor manda «...» cuando vence la espera. Nadie habló: no es un turno del titular."""

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.api.routes.vita_voice import CompletionRequest, history_identity
from app.voice.language import is_silence
from app.voice.transcript import parse_transcript
from tests.test_vita_capture import TOKEN, backend, bodies  # noqa: F401
from tests.test_vita_voice import body, post, rig  # noqa: F401
from tests.test_voice_direct_plan import UI, calls, plan, published, voice  # noqa: F401


def spoken(stream):
    chunks = [json.loads(x[6:]) for x in stream.splitlines() if x.startswith("data: {")]
    assert stream.rstrip().endswith("data: [DONE]")
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)


async def talk(voice, *turns):  # noqa: F811
    """Como el proveedor: cada silencio aumenta su contador y queda en el historial."""
    payload = body("x", tools=UI)
    payload["messages"] = [{"role": role, "content": text} for role, text in turns]
    heard = sum(role == "user" for role, _ in turns)
    response = await post(voice, payload, headers={**voice.headers, "X-Vita-Turn": str(heard)})
    assert response.status_code == 200, response.text
    return spoken(response.text)


@pytest.mark.parametrize("text", ["...", "…", " . . . ", "", "   ", "¿?", "—"])
def test_only_marks_are_silence(text):
    assert is_silence(text)


@pytest.mark.parametrize("text", ["sí", "No...", "5", "¿Qué?", "... abre ejercicio"])
def test_any_letter_or_number_is_speech(text):
    assert not is_silence(text)


async def test_repeated_silence_costs_nothing_and_never_asks(voice, caplog):  # noqa: F811
    caplog.set_level("INFO")
    turns = []
    for streak in range(1, 12):
        turns.append(("user", "..."))
        # Con contenido, para que el proveedor no repita la petición, pero sin palabras.
        assert await talk(voice, *turns) == " "
        assert f"code=silence streak={streak}" in caplog.text
        turns.append(("assistant", " "))
    assert calls(voice) == 0 and not voice.store.receipts
    assert not published(voice) and not voice.requests


@pytest.mark.parametrize(
    "language,order,yes",
    [("es", "Tomé 250 mililitros", "Sí, confirmo"),
     ("en", "I drank 250 milliliters", "Yes, save it")],
)
async def test_silence_keeps_the_open_card(voice, language, order, yes):  # noqa: F811
    voice.store.record.language = language
    plan(voice, ("record_water", "250"))
    turns = [("user", order)]
    turns.append(("assistant", await talk(voice, *turns)))
    assert len(bodies(voice.requests, "propose")) == 1
    planned = calls(voice)
    for _ in range(2):
        turns.append(("user", "..."))
        turns.append(("assistant", await talk(voice, *turns)))
    assert turns[-1][1] == " " and calls(voice) == planned
    assert len(bodies(voice.requests, "propose")) == 1 and len(published(voice)) == 1
    assert not bodies(voice.requests, "confirm")
    voice.pilot = {**voice.pilot, "ready": sha256(TOKEN.encode()).hexdigest()}
    voice.agent.responses = [AIMessage(content="Listo.")]
    await talk(voice, *turns, ("user", yes))
    assert len(bodies(voice.requests, "confirm")) == 1
    assert list(voice.store.receipts) == [1, 2]


def test_silence_inside_a_screen_order_keeps_its_signature_and_results():
    call = {"id": "c1", "type": "function", "function": {"name": "vita_ui", "arguments": "{}"}}
    order = [
        {"role": "user", "content": "Baja un poco"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
    ]
    result = {"role": "tool", "content": '{"status":"observed"}', "tool_call_id": "c1"}
    quiet = [{"role": "user", "content": "..."}, {"role": "assistant", "content": " "}]

    def read(*messages):
        return CompletionRequest(stream=True, messages=list(messages), tools=UI)

    plain, late, early = read(*order, result), read(*order, *quiet, result), read(
        *order, result, *quiet, {"role": "user", "content": "Sigue"}
    )
    assert not late._silence
    assert history_identity(late.messages) == history_identity(plain.messages)
    assert late.messages[-1].content == result["content"]
    assert history_identity(early.messages)[0] == 2


async def test_silence_does_not_consume_a_pending_screen_step(voice):  # noqa: F811
    await talk(voice, ("user", "..."))
    plan(voice, ("record_water", "250"))
    await talk(voice, ("user", "Tomé 250 mililitros"))
    voice.store.receipts[1].status = "control"
    voice.store.receipts[1].pending_step = "paso"
    await talk(voice, ("user", "Tomé 250 mililitros"), ("user", "..."))
    assert voice.store.receipts[1].pending_step == "paso"
    assert voice.store.receipts[1].status == "control"


def test_silence_is_not_imported_as_something_the_patient_said():
    record = SimpleNamespace(
        id="s", conversation_id="c", user_id="u", agent_id="a", version_id=None,
        environment=None, branch_id=None,
    )
    rows = [("user", "Hola"), ("user", "..."), ("agent", "..."), ("user", "…")]
    parsed = parse_transcript({
        "conversation_id": "c", "agent_id": "a", "user_id": "u", "status": "done",
        "transcript": [{"role": role, "message": text} for role, text in rows],
    }, record)
    assert [m.content for m in parsed.messages] == ["Hola", "..."]
