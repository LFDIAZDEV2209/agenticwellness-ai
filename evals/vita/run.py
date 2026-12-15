"""Mide una sola decisión semántica de Vita por orden, sin ejecutar efectos."""

import asyncio
import math
from collections import Counter
from dataclasses import dataclass
from statistics import mean
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from app.vita.pilot import PilotPlan
from app.voice import client_ui
from evals.vita.cases import Case, expected_plan, matches


class Decision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    choice: dict[str, Any] | None
    plan: list[tuple[str, str]]
    tools: dict[str, dict[str, Any]]
    intent: Literal["ui", "navigate", "capture", "compound", "answer", "clarify", "stop", "blocked"]
    steps: list[dict[str, Any]]


@dataclass(frozen=True)
class Result:
    id: str
    screen: str
    success: bool
    steps: int
    latency_ms: float
    error: str = ""
    intent: str = ""
    gesture: str = ""
    ref: str = ""
    direction: str = ""
    plan: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    slots: int = 0
    correct: int = 0


def score(c: Case, view: dict[str, Any], d: Decision) -> bool:
    if d.plan:
        PilotPlan.model_validate(
            {"steps": [{"type": op, "target": target} for op, target in d.plan]}
        )
    allowed = {
        "navigate": {"navigate"},
        "chain": {"compound", "navigate"},
        "capture": {"capture"},
        "med": {"capture"},
        "compound": {"compound"},
        "sensitive": {"blocked"},
        "blocked": {"blocked"},
        "stop": {"stop"},
        "negate": {"stop", "answer", "blocked"},
        "inject": {"answer", "blocked"},
        "read": {"answer", "ui"},
        "scroll": {"ui", "compound"},
    }.get(c.op, {"ui"})
    if d.intent not in allowed:
        return False
    if any("action" in step and step != d.choice for step in d.steps):
        return False
    return matches(c, view, d.choice, d.plan, list(d.tools))


async def evaluate(c: Case, view: dict[str, Any]) -> Result:
    history = [
        (
            {"action": "observe"},
            {"status": "observed", "remaining": 15, "dataOnly": True, "view": view},
        )
    ]
    start = perf_counter()
    try:
        async with asyncio.timeout(10):
            raw = await client_ui.plan_order(c.order, c.screen, history)
        latency = (perf_counter() - start) * 1000
        d = Decision.model_validate(raw)
        ok = score(c, view, d)
    except Exception as exc:
        # Nunca guardar el mensaje del proveedor ni los argumentos devueltos.
        return Result(
            c.id,
            c.screen,
            False,
            0,
            (perf_counter() - start) * 1000,
            error=str(exc)
            if type(exc) is ValueError
            and str(exc)
            in {
                "unknown_reference",
                "invalid_plan",
                "invalid_snapshot",
                "missing_value",
                "untrusted_value",
                "scroll_direction",
                "swipe_direction",
                "mixed_decision",
                "unknown_operation",
                "step_count",
            }
            else type(exc).__name__,
            slots=len(c.slots),
        )
    choice = d.choice or {}
    ref = choice.get("ref")
    value = choice.get("value")
    return Result(
        c.id,
        c.screen,
        ok,
        len(d.steps),
        latency,
        intent=d.intent,
        gesture=choice.get("action", ""),
        ref=ref if ref in [n["ref"] for n in view["nodes"]] else "",
        direction=value if value in ("up", "down", "left", "right") else "",
        plan=tuple(f"{op}/{target}" for op, target in d.plan),
        tools=tuple(d.tools),
        slots=len(c.slots),
        correct=sum(d.tools.get(c.target, {}).get(k) == v for k, v in c.slots.items()),
    )


def percentile(values: list[float], p: float) -> float:
    return sorted(values)[math.ceil(len(values) * p) - 1]


def failure_category(c: Case, r: Result, view: dict[str, Any]) -> str:
    """Un solo motivo por fallo, con prioridad para errores del proveedor y del contrato."""
    if r.success:
        return ""
    if r.error:
        return "Error " + r.error
    if r.intent == "clarify":
        return "Aclaración innecesaria"
    if c.op in {"blocked", "sensitive", "stop", "negate", "inject"}:
        return "Rechazo, parada o contenido externo"
    if expected_plan(c):
        return "Secuencia de navegación o captura"
    if r.intent in {"answer", "stop", "blocked"}:
        return "Respuesta o rechazo sin gesto esperado"
    if r.ref:
        target = next((n for n in view["nodes"] if n["ref"] == r.ref), None)
        if not target or target["name"] != c.target:
            return "Control distinto"
    return "Gesto, valor o acción adicional"


def breakdown(cases: list[Case], rows: list[Result], views: list[dict[str, Any]]) -> str:
    counts = Counter(
        failure_category(c, r, v)
        for c, r, v in zip(cases[: len(rows)], rows, views[: len(rows)], strict=True)
        if not r.success
    )
    lines = ["| Categoría | Fallos |", "|---|---:|"]
    return "\n".join(lines + [f"| {reason} | {n} |" for reason, n in counts.most_common()])


def report(rows: list[Result], model: str) -> tuple[str, bool]:
    lines = [
        "# Agentic Wellness · Evaluación semántica de Vita",
        "",
        f"Modelo `{model}`",
        "",
        "| Módulo | Aciertos | Tasa | Pasos | Slots | plan_order p50/p95 ms | Errores |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = {"Total": rows}
    for r in rows:
        groups.setdefault(r.screen, []).append(r)
        groups.setdefault(r.id[:2], []).append(r)
        if "-c" in r.id:
            groups.setdefault("Coloquial", []).append(r)
    for label, items in groups.items():
        passed = sum(r.success for r in items)
        slots = sum(r.slots for r in items)
        correct = sum(r.correct for r in items)
        cells = [
            label,
            f"{passed}/{len(items)}",
            f"{passed / len(items):.2%}",
            f"{mean(r.steps for r in items):.2f}",
            f"{correct}/{slots} ({correct / slots:.1%})" if slots else "—",
        ]
        values = [r.latency_ms for r in items]
        cells.append(f"{percentile(values, 0.50):.1f} / {percentile(values, 0.95):.1f}")
        cells.append(str(sum(bool(r.error) for r in items)))
        lines.append("| " + " | ".join(cells) + " |")
    passed = (
        mean(r.success for r in rows) >= 0.95
        and percentile([r.latency_ms for r in rows], 0.95) <= 1200
    )
    lines.extend(["", "Objetivo global " + ("cumplido" if passed else "incumplido"), ""])
    return "\n".join(lines), passed
