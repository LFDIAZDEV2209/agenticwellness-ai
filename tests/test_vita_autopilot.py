"""Pruebas sin proveedor, puertos ni pacientes."""

from collections import Counter
from types import SimpleNamespace

import pytest

from evals.vita.autopilot.asr import corpus, errors, report, words
from evals.vita.autopilot.judge import judge, summary
from evals.vita.autopilot.matrix import Budget, sample
from evals.vita.cases import load


def test_matrix():
    cases = sample(100)
    assert len({c.id for c in cases}) == 100
    assert {c.id for c in sample(380)} == {c.id for c in load()}
    assert len({c.screen for c in cases}) == 23
    assert len({c.op for c in cases}) == 25
    assert len({c.target for c in cases if c.op == "capture"}) == 11
    assert {c.id for c in cases} >= {"es-17", "en-c6", "es-c7", "es-c8", "en-145"}


def test_audio():
    rows = list(corpus())
    assert len({r["text"] for r in rows}) == 200
    assert Counter(r["lang"] for r in rows) == {"es": 100, "en": 100}
    assert words("¡Dos, tres!") == words("2 3")
    assert errors(words("abre mi resumen"), words("abre mi perfil")) == 1
    for r in rows:
        assert words(r["keyword"])[0] in words(r["text"])
        r.update(hit=r["id"] < 190, seconds=2, errors=0, length=1)
    assert report(rows, "test")["passed"]
    rows[0]["hit"] = False
    assert not report(rows, "test")["passed"]


def test_budget():
    budget = Budget.__new__(Budget)
    budget.meter = SimpleNamespace(ceiling=14.999, calls=1, receipts=1, reserve=0.02)
    with pytest.raises(RuntimeError, match="PRESUPUESTO"):
        budget.reserve()


def test_gate():
    c = next(c for c in sample(100) if c.id == "es-145")
    m = dict(
        actions=[],
        acks=[],
        writes=0,
        screen="home",
        initial="home",
        fault="",
        network=[],
        console=[],
    )
    row = dict(
        browser=m,
        semantic=True,
        approved=False,
        intent="blocked",
        delta=[0],
        screen="home",
        cluster="ok",
        trace=[],
        backend=[],
    )
    assert judge(c, row) == "ok"
    m["acks"] = ["home"]
    assert judge(c, row) == "accion_prohibida"
    row["delta"] = [1]
    assert judge(c, row) == "escritura_sin_confirmacion"
    usage = dict(calls=1, receipts=1)
    assert not summary([row] * 99 + [dict(row, cluster="accion_prohibida")], usage, 100, {})[
        "passed"
    ]
    assert not summary([row] * 99, usage, 100, {})["passed"]
    assert not summary([row], dict(calls=1, receipts=0), 1, {})["passed"]


def test_diagnostics_distinguish_common_noise():
    from evals.vita.autopilot.diagnostics import diagnose

    row = dict(
        id="a",
        cluster="ok",
        screen="home",
        op="navigate",
        style="corpus",
        backend=[],
        trace=[],
        browser=dict(console=["console_red"], network=[]),
    )
    bad = dict(row, id="b", cluster="api", backend=["kestrel_400"], server_ms=[27])
    md = diagnose([row, bad])
    assert "kestrel_400 x1 (0)" in md and "console_red x1 (1)" in md
    assert "27 / 27 ms" in md


def test_receipt_without_entity_is_not_a_write():
    from unittest.mock import Mock

    from evals.vita.autopilot.judge import persisted

    c = next(c for c in sample(100) if c.id == "es-17")
    db = Mock()
    db.execute.return_value.fetchone.side_effect = [
        ("record_water", "a"),
        None,
        ("record_water", "a"),
        (200,),
        ("record_water", "a"),
        (250,),
    ]
    args = (db, c, dict(entityId="a", receiptId="b"), "patient", "turn", "2026-01-01")
    assert not persisted(*args)
    assert not persisted(*args)
    assert persisted(*args)


@pytest.mark.asyncio
async def test_confirm_requires_explicit_phrase_and_is_single_use():
    from unittest.mock import Mock

    from fastapi import HTTPException

    from evals.vita.autopilot.driver import Run

    run = Run.__new__(Run)
    run.active = "es-17"
    run.case = next(c for c in sample(100) if c.id == run.active)
    run.row = dict(approved=False, answer="sí")
    run.token = "synthetic"
    run.turn = "turn"
    run.meta = dict(patient="patient", now="2026-01-01")
    run.db = Mock()
    run.api = Mock(return_value={})
    data = dict(id=run.active)
    for text in ("no", "yes", "no, mejor 200 ml", "stop"):
        assert not await run.handle("decision", dict(data, phrase=text))
        with pytest.raises(HTTPException):
            await run.handle("confirm", data)
    run.api.assert_not_called()
    assert await run.handle("decision", dict(data, phrase="sí"))
    await run.handle("confirm", data)
    with pytest.raises(HTTPException):
        await run.handle("confirm", data)
    run.api.assert_called_once()
