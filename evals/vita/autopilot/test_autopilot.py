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
