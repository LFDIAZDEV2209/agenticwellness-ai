import pytest
from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from app.vita import pilot
from app.vita.actions import VITA_DESTINATIONS
from app.vita.capture import CAPTURE_PROPOSE_TOOLS


def emit(steps):
    return pilot.plan_ui_actions.invoke(
        {
            "type": "tool_call",
            "name": "plan_ui_actions",
            "args": {"steps": steps},
            "id": "p",
        }
    )


MOVE = {"type": "navigate", "target": "wellness-exercise"}
DEST = {"type": "navigate", "destination": "wellness-exercise"}


def test_voice_batch_requires_capability_unique_tokens_and_complete_ordinary_set():
    kinds = ["record_meal", "record_water", "record_measurement"]
    steps = [{"type": "capture", "target": name} for name in kinds]
    actions = [
        {"type": "capture_proposal", "kind": k, "proposalId": k,
         "requiresAdditionalConfirmation": False} for k in kinds
    ]
    turn = [emit([*steps, MOVE])]
    assert not pilot.pilot_steps(turn, actions, "voice")
    assert not pilot.pilot_steps(turn, actions, "text", batch=True)
    assert not pilot.pilot_steps(turn, actions[:2], "voice", batch=True)
    result = pilot.pilot_steps(turn, list(reversed(actions)), "voice", batch=True)
    assert result == [*actions, DEST]
    actions[0]["requiresAdditionalConfirmation"] = True
    assert not pilot.pilot_steps(turn, actions, "voice", batch=True)
    actions[0].update(requiresAdditionalConfirmation=False, proposalId=kinds[1])
    assert not pilot.pilot_steps(turn, actions, "voice", batch=True)
    with pytest.raises(ValidationError):
        emit([steps[0], MOVE, steps[1]])


@pytest.mark.parametrize("channel", ["text", "voice"])
@pytest.mark.parametrize("destination", VITA_DESTINATIONS)
def test_explicit_destination(channel, destination):
    plan = emit([{"type": "navigate", "target": destination}])
    assert pilot.pilot_steps([plan], [], channel) == [
        {"type": "navigate", "destination": destination}
    ]


@pytest.mark.parametrize("channel", ["text", "voice"])
@pytest.mark.parametrize("kind", CAPTURE_PROPOSE_TOOLS)
def test_confirm_before_open(channel, kind):
    capture = {"type": "capture_proposal", "kind": kind}
    plan = emit([{"type": "capture", "target": kind}, MOVE])
    assert pilot.pilot_steps([plan], [capture], channel) == [capture, DEST]
    assert not pilot.pilot_steps([plan], [], channel)
    assert not pilot.pilot_steps([plan], [capture, capture], channel)


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [MOVE] * 6,
        [{"type": "tap", "target": "save"}],
        [{"type": "navigate", "target": "https://example.org"}],
        [{"type": "tap", "target": "home"}],
        [{"type": "capture", "target": "record_water"}] * 2,
        [{**MOVE, "user_id": "other"}],
        [{"type": "confirm_capture", "target": "home"}],
    ],
)
def test_reject_entire_plan(steps):
    with pytest.raises(ValidationError):
        pilot.PilotPlan(steps=steps)
    message = ToolMessage(content="", name="plan_ui_actions", tool_call_id="p", artifact=steps)
    assert not pilot.pilot_steps([message], [], "voice")


def test_denied_and_sos():
    plan = emit([MOVE] * 5)
    assert not pilot.pilot_steps([plan], [], "whatsapp")
    assert not pilot.pilot_steps([plan], [{"type": "open_sos"}], "voice")
    assert not pilot.pilot_steps([plan, plan], [], "voice")
    assert pilot.pilot_steps([plan], [], "text") == [DEST] * 5
    assert not pilot.enabled({"pilot_required": True}, "voice")
    assert not pilot.enabled({"pilot_required": True, "vita_safety": True}, "whatsapp")
    assert not pilot.pilot_steps([], [DEST], "voice")


def test_parity_with_available_tools_and_destinations():
    assert set(pilot.TARGETS["navigate"]) == set(VITA_DESTINATIONS)
    assert set(pilot.TARGETS["capture"]) == set(CAPTURE_PROPOSE_TOOLS)


@pytest.mark.parametrize(
    "kind,targets", [(k, v) for k, v in pilot.TARGETS.items() if k not in {"navigate", "capture"}]
)
def test_only_registered_controls(kind, targets):
    for target in targets:
        step = {"type": kind, "target": target}
        assert pilot.pilot_steps([emit([step])], [], "voice") == [step]


@pytest.mark.asyncio
async def test_context_is_minimal(monkeypatch):
    async def post(path, user_id, body, timeout):
        assert body == {"sessionId": "s"}
        return 200, {"screen": "home", "revision": 3, "planVersion": 1, "extra": "ignored"}

    monkeypatch.setattr(pilot, "_post", post)
    assert await pilot.pilot_context("owner", "s") == {"screen": "home", "revision": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "replies,reopening,calls,found",
    [
        (["lost", "open"], True, 2, True),
        (["lost", "lost", "open"], True, 2, False),  # Una sola repetición.
        (["lost", "open"], False, 1, False),
        (["conflict", "open"], True, 1, False),
        (["absent", "open"], True, 2, True),  # Caducada: BACK responde 204, no 409.
        (["absent", "absent", "open"], True, 2, False),
        (["absent", "open"], False, 1, False),
        (["disabled", "open"], True, 1, False),
        (["open"], True, 1, True),  # Pantalla sin cambios: ni espera ni relee.
    ],
)
async def test_lost_session_is_read_again_only_once(monkeypatch, replies, reopening, calls, found):
    bodies = {
        "lost": (409, {"status": 409, "detail": "VITA_PILOT_SESSION_LOST"}),
        "conflict": (409, {"status": 409, "detail": "VITA_PILOT_STALE"}),
        "absent": (204, None),
        "disabled": (404, None),
        "open": (200, {"screen": "home", "revision": 1, "planVersion": 1}),
    }
    seen = []

    async def post(path, user_id, body, timeout):
        seen.append((path, user_id, body))
        return bodies[replies[len(seen) - 1]]

    monkeypatch.setattr(pilot, "_post", post)
    monkeypatch.setattr(pilot, "REOPEN_WAIT", 0)
    context = await pilot.pilot_context("owner", "s", reopening)
    assert context == ({"screen": "home", "revision": 1} if found else None)
    assert seen == [("pilot/context", "owner", {"sessionId": "s"})] * calls
