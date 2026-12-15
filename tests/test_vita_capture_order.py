"""Contrato del plan de voz antes de emitir una propuesta."""

import pytest

from app.vita.capture import MeasurementArguments, backend_payload
from app.voice.client_ui import short_reply
from app.voice.order import Operation, Sequence, validated


def plan(op: str, value: str, text: str) -> dict:
    return validated(Sequence(steps=[Operation(op=op, value=value)]).expand(), text, {})


@pytest.mark.parametrize(
    ("text", "metric", "unit"),
    [
        ("Registra mi pulso de setenta", "heart_rate", "bpm"),
        ("Record my heart rate of 70", "heart_rate", "bpm"),
        ("Mi peso es 70kg", "weight", "kg"),
        ("Record my weight of 70 kilograms", "weight", "kg"),
    ],
)
def test_measurement_payload(text, metric, unit):
    op = "record_measurement"
    args = MeasurementArguments.model_validate(plan(op, "70", text)["tools"][op])
    assert backend_payload(op, args) == {"metricCode": metric, "unitCode": unit, "value": 70}


@pytest.mark.parametrize(
    ("op", "value", "text"),
    [
        ("record_measurement", "70", "Mi peso es 70 libras"),
        ("record_measurement", "70", "Peso y pulso de 70"),
        ("record_symptom", "dolor de cabeza", "Registra dolor de cabeza"),
        ("record_symptom", "fiebre", "Registra tos leve"),
        ("record_prn_dose", "", "Tomé la de rescate pautada"),
        ("record_prn_dose", "rescate", "Tomé la de rescate pautada"),
        ("complete_protocol_step", "chest", "Terminé el paso emocional"),
        ("snooze_dose", "30", "Conviene aplazar la toma"),
        ("snooze_dose", "45", "Pospón 45 minutos"),
    ],
)
def test_ask_without_effects(op, value, text):
    result = plan(op, value, text)
    assert result["intent"] == "clarify"
    assert not any(result[k] for k in ("tools", "plan", "steps", "choice"))
    assert short_reply(result, False) != short_reply(result, True)


@pytest.mark.parametrize(
    ("op", "value", "text", "expected"),
    [
        ("complete_protocol_step", "", "Terminé la dieta", {"step": "diet"}),
        ("record_symptom", "tos", "Registra tos leve", {"symptom": "tos", "severity": "mild"}),
        ("record_medication_dose", "skipped", "Omití la dosis", {"status": "omitted"}),
        ("snooze_dose", "15", "En quince minutos", {"snooze_minutes": 15}),
    ],
)
def test_explicit_fields(op, value, text, expected):
    assert plan(op, value, text)["tools"] == {op: expected}
