"""«¿Qué comí ayer?» y «Lee mis avisos» por la ruta vita_voice, con frases propias."""

from unittest.mock import AsyncMock

import pytest

from app.vita.client import _read_result
from app.vita.contracts import NoticesRecord, NutritionRecord, RecordReadResult
from app.voice import spoken_reads
from app.voice.spoken_reads import describe_meals, describe_notices, eaten_question
from tests.test_vita_capture import backend  # noqa: F401
from tests.test_vita_voice import rig  # noqa: F401
from tests.test_voice_direct_plan import calls, plan, published, say, voice  # noqa: F401


def intake(date, code, foods=None, calories=300):
    return {
        "date": date, "mealCode": code, "calories": calories, "proteinG": None, "carbsG": None,
        "fatG": None, "fiberG": None, "waterMl": None, "source": "manual", "foods": foods,
    }


def nutrition(*history):
    return NutritionRecord.model_validate(
        {"date": "2026-12-15", "plan": None, "recommendations": [], "history": list(history)}
    )


def notices(count, *items):
    return NoticesRecord.model_validate({
        "unreadCount": count,
        "items": [{"type": t, "title": title, "sentAt": "2026-12-15T10:00:00Z"}
                  for t, title in items],
    })


DAYS = nutrition(
    intake("2026-12-15", "des", ["Huevos"]),
    intake("2026-12-14", "des", ["Huevos", "Arepa"]),
    intake("2026-12-14", "alm", ["Pollo", "Arroz", "Ensalada"]),
    intake("2026-12-14", "cen"),
    intake("2026-12-14", "agua"),
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("¿Qué comí ayer?", (1, "")),
        ("Vita, dime qué comí ayer", (1, "")),
        ("ayer que comi", (1, "")),
        ("¿Qué comí hoy?", (0, "")),
        ("¿Qué comí?", (0, "")),
        ("¿Qué desayuné hoy?", (0, "des")),
        ("¿Qué almorcé ayer?", (1, "alm")),
        ("¿Qué comí en la cena ayer?", (1, "cen")),
        ("What did I eat yesterday?", (1, "")),
        ("What did I have for breakfast today?", (0, "des")),
        ("Tell me what I ate yesterday", (1, "")),
        ("What did I have today?", None),
        ("¿Qué como hoy?", None),
        ("¿Qué comí ayer que me cayó mal?", None),
        ("Ayer comí arroz", None),
        ("¿Qué comí ayer y qué me toca hoy?", None),
    ],
)
def test_only_a_plain_question_about_past_meals_is_read(text, expected):
    assert eaten_question(text) == expected


@pytest.mark.parametrize(
    "text,language,expected",
    [
        ("¿Qué comí ayer?", "es",
         "Ayer, en el desayuno, huevos y arepa; en el almuerzo, pollo, arroz y ensalada. "
         "Ayer también registraste cena, sin el detalle de los alimentos."),
        ("What did I eat yesterday?", "en", "Yesterday, for breakfast, huevos and arepa;"),
        ("¿Qué merendé hoy?", "es",
         "No tienes la merienda en tu registro de hoy. ¿Quieres contarme qué comiste?"),
        ("What did I have for dinner today?", "en", "You haven't logged dinner for today."),
    ],
)
async def test_meals_are_read_without_the_model(
    voice, monkeypatch, text, language, expected  # noqa: F811
):
    voice.store.record.language = language
    read = AsyncMock(return_value=_read_result(DAYS))
    monkeypatch.setattr(spoken_reads, "read_record", read)
    assert expected in await say(voice, text)
    read.assert_awaited_once_with("nutrition", voice.store.record.user_id)
    assert calls(voice) == 0 and not published(voice) and not voice.requests


async def test_unavailable_meals_are_not_reported_as_empty(voice, monkeypatch):  # noqa: F811
    read = AsyncMock(return_value=RecordReadResult(status="unavailable", code="x"))
    monkeypatch.setattr(spoken_reads, "read_record", read)
    spoken = await say(voice, "¿Qué comí ayer?")
    assert "no pude consultar" in spoken and "No tienes" not in spoken


def test_old_backend_without_foods_still_names_the_meals():
    data = nutrition(intake("2026-12-14", "des"), intake("2026-12-14", "alm"))
    assert describe_meals(data, 1, "", False) == (
        "Ayer registraste desayuno y almuerzo, sin el detalle de los alimentos."
    )


@pytest.mark.parametrize(
    "text,language,expected",
    [
        ("Lee mis avisos", "es",
         "Tienes 2 avisos sin leer: Registra tu almuerzo; un mensaje nuevo."),
        ("Read my notifications", "en",
         "You have 2 unread notifications: a nutrition notice; a new message."),
    ],
)
async def test_notices_are_read_aloud(voice, monkeypatch, text, language, expected):  # noqa: F811
    voice.store.record.language = language
    plan(voice, ("read_notifications", ""))
    data = notices(2, ("nutrition_reminder", "Registra tu almuerzo"), ("chat_message", None))
    monkeypatch.setattr(spoken_reads, "read_record", AsyncMock(return_value=_read_result(data)))
    assert expected in await say(voice, text)
    assert not published(voice) and not voice.agent.prompts


async def test_notices_open_the_inbox_if_they_cannot_be_read(voice, monkeypatch):  # noqa: F811
    plan(voice, ("read_notifications", ""))
    read = AsyncMock(return_value=RecordReadResult(status="unavailable", code="x"))
    monkeypatch.setattr(spoken_reads, "read_record", read)
    assert "wellness-notifications|read_notifications" in await say(voice, "Lee mis avisos")


def test_notice_text_is_data():
    """Un título con dosis, enlaces o marcado se sustituye por el tipo de aviso."""
    data = notices(
        5,
        ("medication_reminder", "Toma 20 mg de enalapril"),
        ("otro", "Visita https://ejemplo.test"),
        ("streak_milestone", "<b>7 días</b>"),
    )
    assert describe_notices(data, False) == (
        "Tienes 5 avisos sin leer. Los más recientes: un aviso de medicamentos; un aviso; "
        "un aviso de tu racha."
    )
    assert describe_notices(notices(0), False) == "No tienes avisos sin leer."
    assert describe_notices(notices(0), True) == "You have no unread notifications."
