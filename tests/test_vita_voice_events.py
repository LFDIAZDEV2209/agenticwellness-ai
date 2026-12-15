"""Catálogo y validación de los eventos de voz, sin base de datos."""

import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.config import get_settings
from app.observability.voice_events import (
    STAGES,
    AiVoiceEventBatch,
    VoiceEventBatch,
    accepted_events,
    is_qa,
)

PHRASE = "me duele la cabeza desde ayer"


def event(**changes):
    return {"id": str(uuid4()), "stage": "card_shown", "code": "shown", "seq": 0, **changes}


def batch(*events, **changes):
    values = {"source": "app", "sessionId": "s1", "userId": str(uuid4()), "events": list(events)}
    return VoiceEventBatch.model_validate({**values, **changes})


def test_catalogo_cerrado_y_sin_codigos_ambiguos():
    for stage in STAGES.values():
        assert {"sources", "ok", "fail"} <= set(stage) <= {"sources", "ok", "fail", "reasons"}
        assert stage["sources"] and set(stage["sources"]) <= {"ai", "api", "app"}
        assert not set(stage["ok"]) & set(stage["fail"])
        assert all(len(code) <= 64 for code in (*stage["ok"], *stage["fail"]))


@pytest.mark.parametrize(
    "changes",
    [
        {"code": PHRASE},
        {"stage": PHRASE},
        {"screen": PHRASE},
        {"tool": PHRASE},
        {"id": PHRASE},
        {"elapsedMs": PHRASE},
        {"elapsedMs": "12"},
        {"elapsedMs": -1},
        {"seq": None},
        {"seq": -1},
        {"stage": "admission", "code": "obsolete"},
        {"note": PHRASE},
        {"stage": "proxy", "code": "completed"},
        {"amount": 3},
    ],
)
def test_descarta_el_evento_invalido_y_conserva_los_demas(changes):
    good = event(screen="wellness-diet", tool="record_meal", elapsedMs=12)
    accepted = accepted_events(batch(event(**changes), good, PHRASE, None))
    assert [str(e.id) for e in accepted] == [good["id"]]


@pytest.mark.parametrize(
    "changes",
    [
        {"release": PHRASE},
        {"release": "me-duele-la-cabeza"},
        {"sessionId": PHRASE},
        {"userId": None},
        {"sessionToken": "x"},
        {"providerTurn": 1},
        {"ordinal": 1},
        {"source": "ai"},
        {"patientId": "x"},
    ],
)
def test_rechaza_el_sobre_sin_repetir_valores(changes):
    with pytest.raises(ValidationError) as error:
        batch(event(), **changes)
    assert PHRASE not in str(error.value)


def test_motivo_sin_catalogar_no_pierde_el_fallo_ni_guarda_el_valor():
    sent = [
        event(stage="proxy", code="client_aborted", reason="waiting_first_token"),
        event(stage="proxy", code="upstream_rejected", reason=PHRASE),
        event(stage="publish", code="stale", reason=PHRASE),
        event(stage="proxy", code="upstream_rejected", reason=3),
    ]
    values = {"source": "api", "sessionId": "s1", "userId": str(uuid4()), "events": sent}
    accepted = accepted_events(VoiceEventBatch.model_validate(values))
    assert [e.reason for e in accepted] == ["waiting_first_token", "unknown", "unknown"]


@pytest.mark.parametrize(
    "code,reason,kept",
    [
        ("invalid_ui_binding", "foreign_same_args", "foreign_same_args"),
        ("ui_step_not_pending", "cut_changed_prefix", "cut_changed_prefix"),
        ("invalid_ui_binding", PHRASE, "unknown"),
        ("invalid_ui_pair", None, None),
    ],
)
def test_retorno_de_pantalla_rechazado_tiene_codigo_propio(code, reason, kept):
    sent = event(stage="ui_return", code=code, reason=reason)
    values = {"sessionToken": "x", "events": [sent]}
    accepted = accepted_events(AiVoiceEventBatch.model_validate(values))
    assert [(e.code, e.reason) for e in accepted] == [(code, kept)]
    # Solo lo informa la IA.
    assert accepted_events(batch(sent)) == []


def test_lo_perdido_lleva_siempre_su_cantidad():
    def lost(**changes):
        return event(stage="capture", code="lost", **changes)

    sent = [lost(amount=7), lost(), lost(amount=0), lost(amount="7")]
    values = {"source": "api", "sessionToken": "invalid", "events": sent}
    accepted = accepted_events(VoiceEventBatch.model_validate(values))
    assert [e.amount for e in accepted] == [7]
    # El teléfono no puede informar de pérdidas.
    assert accepted_events(batch(lost(amount=7))) == []


def test_tope_por_envio():
    assert len(accepted_events(batch(*(event() for _ in range(60))))) == 50


def test_marca_qa_solo_por_configuracion(monkeypatch):
    user = str(uuid4())
    assert not is_qa(user)
    monkeypatch.setattr(get_settings(), "vita_qa_user_ids", f" {user.upper()} , ")
    assert is_qa(user) and not is_qa("") and not is_qa(str(uuid4()))


def test_catalogo_es_json_estable():
    # La API y la app llevan copia: el fichero no depende de código Python.
    assert json.loads(json.dumps(STAGES)) == STAGES
