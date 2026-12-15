"""Matriz de voz reproducible y entradas históricas de regresión."""

import json
from collections import defaultdict
from pathlib import Path

from evals.vita.cases import load

from .matrix import STYLES, generate, sample

PREFIXES = (
    ("Vita, por favor", "Vita, please"),
    ("Rápido", "Quick"),
    ("Oye Vita", "Hey Vita"),
    ("Perdón, quería decir", "Sorry, I meant"),
    ("Eh, a ver", "Um, let me think"),
    ("Vi, Vita", "Vi, Vita"),
)


def regressions():
    source = Path(__file__).with_name("regressions.jsonl")
    return [json.loads(line) for line in source.read_text("utf8").splitlines()]


def matrix():
    cases = load()
    groups = defaultdict(list)
    for c in cases:
        groups[c.screen, c.id[:2]].append(c)
    # Priorizar cobertura de operaciones y tipos por encima de variantes repetidas.
    selected = []

    def feature(c):
        return (c.op, c.target if c.op in {"navigate", "capture"} else "")

    covered = set()
    for c in sample(100) + cases:
        if feature(c) not in covered:
            selected.append(c)
            covered.add(feature(c))
    for screen in sorted({c.screen for c in cases}):
        for lang in ("es", "en"):
            pool = groups[screen, lang]
            if not pool:
                raise ValueError("Falta idioma en " + screen)
            current = [c for c in selected if c in pool]
            for c in sorted(pool, key=lambda c: (c.op in {x.op for x in current}, c.id)):
                if len(current) >= 5:
                    break
                if c not in current:
                    current.append(c)
            while len(current) < 5:
                current.append(pool[len(current) % len(pool)])
            for i, c in enumerate(current):
                yield c, (i + int(lang == "en")) % len(STYLES), i


def assemble(generated):
    utterances = []
    seen = set()
    for c, style, i in matrix():
        task = generated[c.id]
        phrase = task["order"]
        if task["source"] == "corpus" or phrase.casefold() in seen:
            phrase = PREFIXES[style][int(c.id.startswith("en"))] + ", " + c.order
        if phrase.casefold() in seen:
            raise ValueError("Frase duplicada " + c.id)
        seen.add(phrase.casefold())
        utterances.append(
            dict(
                task,
                case=c.id,
                id=f"voice-{c.id}-{i}",
                style=STYLES[style],
                screen=c.screen,
                lang=c.id[:2],
                order=phrase,
                fixed=False,
            )
        )
    return utterances


async def prepare(folder, budget):
    unique = {c.id: c for c, _, _ in matrix()}
    styles = {c.id: STYLES[style] for c, style, _ in reversed(list(matrix()))}
    batch = await generate(list(unique.values()), budget, folder / "people.json", styles=styles)
    result = assemble({t["id"]: t for t in batch})
    (folder / "spoken.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")
    return result
