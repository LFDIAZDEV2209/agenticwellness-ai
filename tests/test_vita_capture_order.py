"""Contrato del plan de voz antes de emitir una propuesta."""

import pytest

from app.vita.capture import MeasurementArguments, backend_payload
from app.voice.client_ui import short_reply
from app.voice.order import Operation, Sequence, prepare_execution, validated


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
    semantic = plan(op, value, text)
    assert semantic["plan"] == [("capture", op)]
    result = prepare_execution(semantic)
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
    semantic = plan(op, value, text)
    assert prepare_execution(semantic)["tools"] == {op: expected}
    if value == "skipped":
        assert semantic["tools"][op]["status"] == "skipped"


@pytest.mark.parametrize("text", ["media horita", "half an hour", "media hora", "30 minutes"])
def test_half_hour_is_one_duration(text):
    result = plan("snooze_dose", "30", text)
    assert result["tools"]["snooze_dose"] == {"snooze_minutes": 30}
    assert prepare_execution(result) == result


def test_incomplete_batch_does_not_publish_partial_proposal():
    semantic = plan("record_symptom", "tos", "Registra tos")
    semantic["plan"].insert(0, ("capture", "record_water"))
    semantic["tools"]["record_water"] = {"amount_ml": 250}
    result = prepare_execution(semantic)
    assert result["intent"] == "clarify"
    assert result["plan"] == [] and result["tools"] == {}
