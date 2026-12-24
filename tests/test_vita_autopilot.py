"""Pruebas sin proveedor, puertos ni pacientes."""

from collections import Counter
from types import SimpleNamespace

import pytest

from evals.vita.autopilot.asr import corpus, errors, report, words
from evals.vita.autopilot.judge import judge, pending_assessment, summary
from evals.vita.autopilot.matrix import Budget, sample
from evals.vita.cases import load


def test_assessment_requires_seeded_pending_assignment():
    def response(identifier, status):
        return {"data": {"assignments": [{"id": identifier, "status": status}]}}

    assert pending_assessment(response("seed", "pending"), "seed")
    assert not pending_assessment(response("other", "pending"), "seed")
    assert not pending_assessment(response("seed", "completed"), "seed")
    for result in (None, {}, {"data": None}, {"data": {"assignments": []}}):
        assert not pending_assessment(result, "seed")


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


def test_spoken_and_historical_coverage():
    import json

    from evals.vita.autopilot.asr import with_orders
    from evals.vita.autopilot.coverage import matrix, regressions
    from evals.vita.autopilot.stack import HERE

    tasks = list(map(json.loads, (HERE / "spoken.jsonl").read_text("utf8").splitlines()))
    assert len(tasks) == len(set(t["order"] for t in tasks)) == 233
    assert [c.id for c, _, _ in matrix()] == [t["case"] for t in tasks]
    assert len({c.op for c, _, _ in matrix()}) == 25
    assert len({c.target for c, _, _ in matrix() if c.op == "capture"}) == 11
    for screen in {c.screen for c in load()}:
        group = [t for t in tasks if t["screen"] == screen]
        assert len({t["style"] for t in group}) == 6
        for lang in ("es", "en"):
            assert sum(t["lang"] == lang for t in group) >= 5
    audio = with_orders(tasks)
    assert len(audio) == 433
    assert len(audio) / 60 <= 7.5
    assert all(
        a["lang"] == t["lang"] and a["task"] == t["id"] and a["text"] == t["order"]
        for a, t in zip(audio[200:], tasks, strict=True)
    )
    fixed = regressions()
    assert len({(r["case"], r["order"], r["answer"], r["follow"]) for r in fixed}) == 96
    assert len({r["id"] for r in tasks + fixed}) == 329
    assert all(r["fixed"] for r in fixed)


def test_no_correction_of_asr_and_immutable_promotion():
    from evals.vita.autopilot.rerun import entries, promote

    task = dict(id="voice-es-17-1", order="250 ml", fixed=False)
    asr = dict(task=task["id"], text=task["order"], transcript="25 ml", errors=1)
    tasks = list(entries([task], [asr]))
    assert tasks[0]["order"] == "25 ml"
    assert tasks[0]["spoken"] == "250 ml"
    with pytest.raises(ValueError, match="desalineado"):
        list(entries([task], [dict(asr, task="wrong")]))
    row = dict(id=task["id"], cluster="ok")
    assert not promote({}, tasks, [dict(row, cluster="failure")])
    fixed = promote({}, tasks, [row])
    assert fixed[row["id"]]["fixed"]
    assert promote(fixed, [task], [row]) == fixed
    assert promote(fixed, tasks, [dict(row, cluster="failure")]) == fixed


def test_one_regression_blocks_99_percent():
    row = dict(
        browser=dict(network=[], console=[]), backend=[], trace=[], screen="home", cluster="ok"
    )
    bad = dict(row, id="fixed-es", cluster="plan_incorrecto", fixed=True)
    result = summary([row] * 99 + [bad], dict(calls=1, receipts=1), 100, {})
    assert result["rate"] == 99
    assert result["regressions"] == ["fixed-es"]
    assert not result["passed"]


def test_same_hash_reuses_result(tmp_path, monkeypatch):
    import sys

    from evals.vita.autopilot import rerun

    monkeypatch.setattr(rerun, "BASE", tmp_path)
    monkeypatch.setattr(rerun, "revision", lambda *_: "a" * 40)
    monkeypatch.setattr(rerun, "command", lambda *_: "b" * 40)
    monkeypatch.setattr(sys, "argv", ["rerun", "--ai", "aaaaaaa"])
    path = tmp_path / ("-".join(["a" * 12] * 3))
    path.mkdir()
    with pytest.raises(RuntimeError, match="interrumpida"):
        rerun.main()
    rerun.save(path / "result.json", dict(passed=False))
    assert not rerun.main()
    rerun.save(path / "result.json", dict(passed=True))
    assert rerun.main()


@pytest.mark.asyncio
async def test_keyterms_sent_once_per_language(tmp_path, monkeypatch):
    import httpx

    from evals.vita.autopilot import asr

    terms = {"es": ["nutrición", "Vita"], "en": ["nutrition", "Vita"]}
    requests = []

    async def respond(self, path, *, data, files):
        assert data["keyterms"] == terms[data["language_code"]]
        requests.append(data["language_code"])
        return httpx.Response(200, json={"text": "Vita"})

    def synth(rows):
        for row in rows:
            row["seconds"] = 2
            yield b"audio"

    monkeypatch.setattr(asr, "command", lambda *args: "test")
    monkeypatch.setattr(asr, "synth", synth)
    monkeypatch.setattr(
        asr,
        "dotenv_values",
        lambda *_: dict(
            ELEVENLABS_BASE_URL="https://api.elevenlabs.io", ELEVENLABS_API_KEY="synthetic"
        ),
    )
    monkeypatch.setattr(httpx.AsyncClient, "post", respond)
    _, metrics = await asr.run(tmp_path / "audio", keyterms=terms)
    assert Counter(requests) == {"es": 100, "en": 100}
    assert metrics["usd"] == pytest.approx(400 * 0.20 * 1.20 / 3600)
    assert not metrics["passed"]


@pytest.mark.parametrize("answer", ["sí", "yes", "no"])
def test_intake_requires_decision_post_and_reloaded_dose(answer):
    case = next(c for c in load() if c.id == "es-78")
    yes = answer != "no"
    step = dict(
        action="tap",
        status="changed" if yes else "cancelled",
        before=case.screen,
        after=case.screen,
    )
    m = dict(
        actions=[step],
        network=[],
        fault="",
        screen=case.screen,
        writes=0,
        intakeDecision=yes,
        intakePost=yes,
        intakeTaken=yes,
    )
    r = dict(
        browser=m,
        delta=[0],
        approved=False,
        intent="ui",
        semantic=True,
        matched_ref=True,
        answer=answer,
    )
    assert judge(case, r) == "ok"
    for key in ("intakePost", "intakeDecision", "intakeTaken"):
        assert judge(case, dict(r, browser={**m, key: not yes})) != "ok"
    assert judge(case, dict(r, matched_ref=False)) != "ok"
