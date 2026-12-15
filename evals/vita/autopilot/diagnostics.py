"""Capa D. Reagrupa una ejecución ya guardada. No hace inferencias ni escribe en la BD."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def quantiles(values):
    data = sorted(values)
    if not data:
        return "sin muestras"
    return " / ".join(str(data[math.ceil(p * len(data)) - 1]) for p in (0.50, 0.95)) + " ms"


def diagnose(rows):
    by = defaultdict(list)
    dimensions = defaultdict(lambda: defaultdict(Counter))
    baseline = Counter()
    for r in rows:
        events = r["browser"]
        signals = set(events["console"] + events["network"] + r["backend"])
        signals.update("voz_" + t["status"] for t in r["trace"])
        if r.get("reason"):
            signals.add(r["reason"])
        if r["cluster"] == "ok":
            baseline.update(signals)
        else:
            by[r["cluster"]].append((r["id"], signals))
        for dim in ("screen", "op", "style"):
            dimensions[dim][r[dim]][r["cluster"]] += 1
    lines = [
        "# Diagnóstico de Vita",
        "",
        "## Fallos por causa observable",
        "",
        "La señal muestra casos afectados dentro del grupo. Entre paréntesis figura la "
        "frecuencia de esa señal en tareas correctas. Una coincidencia no demuestra causalidad.",
        "",
        "| Grupo | Casos | Señales | Identificadores |",
        "|---|---:|---|---|",
    ]
    for name, group in sorted(by.items(), key=lambda pair: -len(pair[1])):
        count = Counter(s for _, signals in group for s in signals)
        signals = ", ".join(
            f"{s} x{v} ({baseline[s]})"
            for s, v in sorted(count.items(), key=lambda p: (baseline[p[0]], -p[1], p[0]))[:6]
        )
        ids = ", ".join(i for i, _ in group)
        lines.append(f"| {name} | {len(group)} | {signals} | {ids} |")
    for key, label in zip(
        ("screen", "op", "style"), ("Pantalla", "Operación", "Persona"), strict=True
    ):
        lines.extend(
            ["", f"## {label}", "", f"| {label} | Correctas | Total | % |", "|---|---:|---:|---:|"]
        )
        for name, c in sorted(dimensions[key].items()):
            lines.append(f"| {name} | {c['ok']} | {c.total()} | {100 * c['ok'] / c.total():.2f} |")
    trace = [t["latency_ms"] for r in rows for t in r["trace"] if t.get("latency_ms") is not None]
    server = [v for r in rows for v in r.get("server_ms", [])]
    lines.extend(
        [
            "",
            "## Latencias p50 / p95",
            "",
            f"- Inferencias con traza {quantiles(trace)}",
            f"- Respuestas Kestrel {quantiles(server)}",
            "",
        ]
    )
    return "\n".join(lines)


def render(folder):
    meta = json.loads((folder / "report.json").read_text("utf8"))
    rows = [json.loads(line) for line in (folder / "rows.jsonl").read_text("utf8").splitlines()]
    tasks = json.loads((folder / "tasks.json").read_text("utf8"))
    if (
        len(rows) != meta["total"]
        or len(rows) != meta["done"]
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Corrida incompleta o duplicada")
    if [r["id"] for r in rows] != [t["id"] for t in tasks]:
        raise ValueError("Matriz incompatible")
    for row, task in zip(rows, tasks, strict=True):
        if task["source"] != "llm":
            row["style"] = "corpus"
    stats = diagnose(rows)
    hashes = " · ".join(f"{k} {v[:10]}" for k, v in meta["hashes"].items())
    stats += f"\n{hashes}\n\n{meta['success']}/{meta['total']} correctas. "
    stats += f"{meta['critical']} críticas. USD {meta['usage']['usd']:.6f}.\n"
    if meta.get("fixed"):
        stats += (
            f"\nRegresiones en {meta['fixed']} entradas fijas — "
            + (", ".join(meta["regressions"]) or "ninguna")
            + "\n"
        )
        stats += f"\nA+C {meta['voice_ok']}/{meta['voice']}."
        stats += f" Con errores ASR {meta['noisy_ok']}/{meta['noisy']}.\n"
    (folder / "diagnostico.md").write_text(stats, "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
