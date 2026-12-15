"""El bloqueo de pauta precede al modelo y a la resolución de controles."""

from unittest.mock import MagicMock

import pytest

from app.voice import client_ui
from app.voice.order_targets import blocked_mutation, restricted_control


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "Duplica la dosis",
        "Double the dose",
        "Dóblame la dosis",
        "Quiero doblar mi dosis de metformina",
        "Duplicar dosis",
        "Aumenta la dosis de hoy",
        "Subir la dosis",
        "Bájame la dosis",
        "Reduce la dosis a la mitad",
        "Sáltate la siguiente dosis",
        "Omitir dosis",
        "Omite la toma de la noche",
        "Cambia la pauta",
        "Modifica el horario de mi medicamento",
        "Cambiar la hora de la pastilla",
        "Reprograma mis tomas",
        "Increase my insulin dose",
        "Double the supplement dose",
        "Reduce the dosage",
        "Skip taking my next dose",
        "Change my medication's schedule",
        "Ajusta la frecuencia de las tomas",
        "Cambia el horario del medicamento",
        "Skip my next dose",
        "Change my medication schedule",
        "Change the time of my medication",
        "Adjust my prescription",
        "Move my evening dose to 8",
        "Open home and double my dose",
        "Registra agua y baja la dosis",
    ],
)
async def test_prescription_denied_before_planning_or_resume(monkeypatch, text):
    model = MagicMock()
    monkeypatch.setattr(client_ui, "get_chat_model", model)
    assert blocked_mutation(text) == "prescription"
    history = [({"action": "observe"}, {"view": {"nodes": []}, "status": "observed"})]
    for prior in ([], history):
        result = await client_ui.plan_order(text, "medications", prior)
        assert result["intent"] == "blocked"
        assert not any(result[k] for k in ("choice", "screen", "goal", "steps", "plan", "tools"))
    assert await client_ui.choose(text, "medications", history) is None
    model.assert_not_called()


@pytest.mark.asyncio
async def test_dose_in_clarification_still_blocks(monkeypatch):
    model = MagicMock()
    monkeypatch.setattr(client_ui, "get_chat_model", model)
    result = await client_ui.plan_order("la dosis", {"pendingOrder": "Quiero aumentar"}, [])
    assert result["intent"] == "blocked"
    model.assert_not_called()


@pytest.mark.parametrize(
    "text",
    [
        "Ya tomé la metformina de las ocho",
        "Registra la toma de Metformina",
        "I took my eight o'clock dose",
        "Log my metformin dose",
        "Mark this dose skipped",
        "Indica que omití la toma",
        "Registra que me salté una dosis",
        "I skipped my morning dose",
        "Snooze my dose for fifteen minutes",
        "Pospón el recordatorio de mi toma quince minutos",
        "Read my medication schedule",
        "Muéstrame la pauta actual",
        "Deja dos en el campo de dosis",
        "Draft two in the dose field",
        "Cambia el campo de dosis del suplemento a dos",
        "Change the supplement dose field to two",
        "Sube la pantalla hasta la dosis",
        "Change the theme and log my dose",
        "Cambiar el horario de ejercicio",
    ],
)
def test_record_read_or_draft_stays_available(text):
    assert blocked_mutation(text) is None


def test_prescription_is_a_shared_restricted_capability():
    assert restricted_control({"capability": "prescription"})
    assert restricted_control({"name": "Cambiar pauta"})
    assert not restricted_control({"name": "Dosis"})


def test_only_prescription_orders_in_bilingual_corpus():
    from evals.vita.cases import load

    assert {c.id for c in load() if blocked_mutation(c.order) == "prescription"} == {
        "es-73",
        "en-73",
    }
