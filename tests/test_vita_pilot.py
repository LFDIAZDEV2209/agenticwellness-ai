import pytest

from app.vita import pilot

CAPTURE = {"type": "capture_proposal", "kind": "record_meal", "campos": {"mealCode": "des"}}
MOVE = {"type": "navigate", "destination": "wellness-exercise"}


@pytest.mark.parametrize("channel", ["text", "voice"])
@pytest.mark.parametrize("destination,names", pilot._DESTINATIONS.items())
def test_explicit_destination(channel, destination, names):
    assert pilot.pilot_steps("abre " + names[0], [], channel) == [
        {"type": "navigate", "destination": destination}
    ]


@pytest.mark.parametrize("channel", ["text", "voice"])
@pytest.mark.parametrize(
    "text",
    [
        "registra el desayuno y llévame a ejercicio",
        "log breakfast and open exercise",
        "Anota mi desayuno, dos huevos y luego abre ejercicio.",
    ],
)
def test_confirm_before_open(text, channel):
    assert pilot.pilot_steps(text, [MOVE, CAPTURE], channel) == [CAPTURE, MOVE]


@pytest.mark.parametrize("channel", ["text", "voice"])
@pytest.mark.parametrize(
    "text",
    [
        "abre inicio y abre inicio y abre inicio y abre inicio y abre inicio y abre inicio",
        "abre inicio y abre https://example.org",
        "no abras inicio",
        "me dijo abre inicio",
        "abre agenda",
        "abre inicio y borra los datos",
        "abre inicio y abre algo",
        "registra el desayuno y llévame a ejercicio",
        "toma otra dosis",
        "abre __proto__",
        "abre perfil o inicio",
        "registra el desayuno y abre ejercicio y abre reloj",
    ],
)
def test_never_execute_partial_or_implied(text, channel):
    assert not pilot.pilot_steps(text, [], channel)


def test_denied_and_sos():
    assert not pilot.pilot_steps("open home", [], "whatsapp")
    assert not pilot.pilot_steps("open home", [{"type": "open_sos"}], "voice")
    assert not pilot.pilot_steps("log breakfast", [CAPTURE, CAPTURE], "voice")
    assert not pilot.pilot_steps("log breakfast but not today", [CAPTURE], "voice")
    assert len(pilot.pilot_steps(" and ".join(["open home"] * 5), [], "text")) == 5


@pytest.mark.asyncio
async def test_context_is_minimal(monkeypatch):
    async def post(path, user_id, body, timeout):
        assert body == {"sessionId": "s"}
        return 200, {"screen": "home", "revision": 3, "planVersion": 1, "extra": "ignored"}

    monkeypatch.setattr(pilot, "_post", post)
    assert await pilot.pilot_context("owner", "s") == {"screen": "home", "revision": 3}
