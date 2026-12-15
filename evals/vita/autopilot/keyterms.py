"""Repite A con la misma lista de vocabulario para todas las frases de un idioma."""

import argparse
import asyncio
import json
import re
import subprocess
from pathlib import Path

from .asr import MEDS, run
from .stack import APP, HERE, HIDDEN, clean_env, command


def vocabulary(sha):
    if not re.fullmatch("[a-f0-9]{7,40}", sha):
        raise ValueError("Revisión inválida")
    revision = command("git", "rev-parse", "--verify", sha + "^{commit}", cwd=APP)
    # La lista se establece antes de transcribir. No se elige por frase.
    fixture = {
        lang: [pair[i] for pair in MEDS]
        + (["magnesio", "calcio"] if not i else ["magnesium", "calcium"])
        for i, lang in enumerate(("es", "en"))
    }
    result = subprocess.run(
        ["node", str(HERE / "vocabulary.mjs"), str(APP), revision],
        input=json.dumps(fixture).encode(),
        capture_output=True,
        timeout=20,
        creationflags=HIDDEN,
        env=clean_env(),
        check=True,
    )
    return revision, json.loads(result.stdout)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--app", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    revision, terms = vocabulary(args.app)
    _, metrics = await run(args.out, keyterms=terms)
    metrics["antares"] = revision
    (args.out / "report.json").write_text(json.dumps(metrics, indent=2), "utf8")
    print(metrics["hits"], metrics["wer"], metrics["usd"], metrics["keyterm_count"])
    if not metrics["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
