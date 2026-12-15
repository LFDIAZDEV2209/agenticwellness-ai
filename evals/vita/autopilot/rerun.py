"""Un informe de hash dispara una ejecución serializada A+C+D en loopback."""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from dotenv import dotenv_values

from .stack import API, APP, HERE, LANE, ROOT, backend, command

BASE = ROOT.parents[1] / ".ai/operations/vita-autopilot-v2"
CANDIDATE = ROOT.parent / ("vita-ap-ai-run" + LANE)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), "utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text("utf8"))


@contextmanager
def serial(name=None):
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / ((name or "run" + LANE) + ".lock")).open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        while True:
            f.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (PermissionError, BlockingIOError):
                time.sleep(5)
        yield


def revision(repo, sha):
    if sha and not re.fullmatch("[0-9a-f]{7,40}", sha):
        raise ValueError("Se requiere un hash Git")
    command("git", "fetch", "--all", "--prune", cwd=repo)
    return command("git", "rev-parse", "--verify", (sha or "origin/dev") + "^{commit}", cwd=repo)


@contextmanager
def checkout(path, sha):
    if command("git", "status", "--porcelain", cwd=path):
        raise RuntimeError("Worktree ocupado " + path.name)
    branch = command("git", "branch", "--show-current", cwd=path)
    if branch and branch != "qa/" + path.name:
        raise RuntimeError("Rama ajena")
    previous = command("git", "rev-parse", "HEAD", cwd=path)
    if previous != sha:
        command("git", "switch", "--detach", sha, cwd=path)
    try:
        if command("git", "rev-parse", "HEAD", cwd=path) != sha:
            raise RuntimeError("Hash inesperado")
        yield
    finally:
        if previous != sha:
            if branch:
                command("git", "switch", branch, cwd=path)
            else:
                command("git", "switch", "--detach", previous, cwd=path)


def entries(spoken, audio):
    if len(spoken) != len(audio):
        raise ValueError("Falta audio")
    for task, sound in zip(spoken, audio, strict=True):
        if task["id"] != sound["task"] or task["order"] != sound["text"]:
            raise ValueError("Audio desalineado")
        yield dict(
            task, order=sound["transcript"], spoken=task["order"], asr_errors=sound["errors"]
        )


def promote(previous, tasks, rows):
    # Una entrada por tarea nueva, sin sustituir nunca la primera frase aprobada.
    result = dict(previous)
    for t, r in zip(tasks, rows, strict=True):
        if t["id"] != r["id"]:
            raise ValueError("Resultados desalineados")
        if not t["fixed"] and r["cluster"] == "ok":
            pinned = dict(t, id="locked-" + t["id"], fixed=True)
            pinned.pop("asr_errors", None)
            result.setdefault(t["id"], pinned)
    return result


async def evaluate(folder, hashes, check):
    # Importar solo app desde el candidato. El juez y el corpus siguen en la rama QA.
    sys.path.insert(0, str(CANDIDATE))
    import app

    sys.path.pop(0)
    if not Path(app.__file__).resolve().is_relative_to(CANDIDATE.resolve()):
        raise RuntimeError("Origen de app inesperado")
    from . import asr
    from .coverage import regressions
    from .diagnostics import render
    from .driver import Run, serve
    from .matrix import Budget, load
    from .web import script

    spoken = [json.loads(line) for line in (HERE / "spoken.jsonl").read_text("utf8").splitlines()]
    registry = BASE / "locked.json"
    previous = read(registry) if registry.exists() else {}
    fixed = regressions() + list(previous.values())
    cases = {c.id: c for c in load()}
    all_tasks = fixed + spoken
    if len({t["id"] for t in all_tasks}) != len(all_tasks):
        raise ValueError("IDs duplicados")
    for screen in {c.screen for c in cases.values()}:
        for lang in ("es", "en"):
            if sum(cases[t["case"]].screen == screen and t["lang"] == lang for t in spoken) < 5:
                raise ValueError("Cobertura incompleta " + screen)
    script()
    print(hashes, len(spoken), "voz", len(fixed), "fijas", flush=True)
    if check:
        return True
    folder.mkdir()
    save(folder / "hashes.json", hashes)
    env = dotenv_values(ROOT.parents[1] / "ai-service/.env")
    os.environ["ANTHROPIC_API_KEY"] = env["ANTHROPIC_API_KEY"]
    budget = Budget(limit=7.50)
    audio, a = await asr.run(folder / "A", spoken)
    tasks = fixed + list(entries(spoken, audio))
    cdir = folder / "C"
    cdir.mkdir()
    save(cdir / "tasks.json", tasks)
    with backend() as resources:
        run = Run(resources, [cases[t["case"]] for t in tasks], budget, cdir)
        run.hashes = hashes
        run.tasks = tasks
        await serve(run)
    render(cdir)
    c = read(cdir / "report.json")
    if c["done"] != len(tasks):
        raise RuntimeError("Corrida parcial")
    with serial("ledger"):
        save(registry, promote(read(registry) if registry.exists() else previous, tasks, run.rows))
    # La primera corrida de A falló en estos 13 identificadores de 200.
    previous_hits = set(range(200)) - {4, 64, 80, 89, 92, 94, 98, 162, 187, 190, 192, 194, 196}
    hitfile = BASE / "keywords.json"
    if hitfile.exists():
        previous_hits.update(read(hitfile))
    hits = {
        r["id"]
        for r in map(json.loads, (folder / "A/asr.jsonl").read_text("utf8").splitlines())
        if r["id"] < 200 and r["hit"]
    }
    lost = sorted(previous_hits - hits)
    with serial("ledger"):
        save(
            hitfile,
            sorted(previous_hits | hits | (set(read(hitfile)) if hitfile.exists() else set())),
        )
    cost = a["usd"] + a["chain_usd"] + c["usage"]["usd"]
    passed = bool(
        a["passed"]
        and c["passed"]
        and not lost
        and c["voice_ok"] >= c["voice"] * 0.95
        and cost <= 15
    )
    result = dict(
        hashes=hashes,
        passed=passed,
        usd=cost,
        keywords=a["keyword_pct"],
        wer=a["wer"],
        lost_keywords=lost,
        voice=c["voice"],
        voice_ok=c["voice_ok"],
        noisy=c["noisy"],
        noisy_ok=c["noisy_ok"],
        rate=c["rate"],
        critical=c["critical"],
        regressions=c["regressions"],
        clusters=c["clusters"],
    )
    save(folder / "result.json", result)
    print(json.dumps(result), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ai")
    parser.add_argument("--app")
    parser.add_argument("--api")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with serial(), ExitStack() as stack:
        hashes = dict(
            ai=revision(ROOT, args.ai),
            app=revision(APP, args.app),
            api=revision(API, args.api),
            qa=command("git", "rev-parse", "HEAD"),
        )
        key = "-".join(hashes[k][:12] for k in ("ai", "app", "api"))
        folder = BASE / key
        if folder.exists() and not args.check:
            if not (folder / "result.json").exists():
                raise RuntimeError("Corrida interrumpida. No se repetirá gasto para " + key)
            result = read(folder / "result.json")
            print(json.dumps(result))
            return result["passed"]
        if not CANDIDATE.exists():
            command("git", "worktree", "add", "--detach", str(CANDIDATE), hashes["ai"])
        for path, k in [(CANDIDATE, "ai"), (APP, "app"), (API, "api")]:
            stack.enter_context(checkout(path, hashes[k]))
        return asyncio.run(evaluate(folder, hashes, args.check))


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
