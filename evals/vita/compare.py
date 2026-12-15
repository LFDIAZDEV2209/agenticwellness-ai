"""Regresión C1 con Haiku 5.5 low y un máximo de cinco dólares por corrida."""

import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from app.llm.private_models import PrivateChatAnthropic
from app.voice import client_ui
from evals.vita.cases import load, snapshot
from evals.vita.run import breakdown, evaluate, report

# USD por millón de tokens. Entrada, salida, escritura a 5 minutos y lectura.
VARIANT = "claude-haiku-5-5:low"
RATES = {VARIANT: (0.1, 0.5, 0.125, 0.01)}
LIMIT = 5
OUTPUT = 1024


class Meter(BaseCallbackHandler):
    run_inline = True

    def __init__(self, name: str) -> None:
        self.rates = RATES[name]
        self.tokens = [0, 0, 0, 0]
        self.receipts = 0
        self.calls = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        usage = response.generations[0][0].message.usage_metadata
        if not usage:
            return
        details = usage.get("input_token_details", {})
        read = details.get("cache_read", 0)
        write = details.get("cache_creation", 0)
        raw = usage["input_tokens"] - read - write
        if raw < 0:
            return
        self.tokens = [
            a + b
            for a, b in zip(self.tokens, [raw, usage["output_tokens"], write, read], strict=True)
        ]
        self.receipts += 1

    @property
    def cost(self) -> float:
        return sum(n * r for n, r in zip(self.tokens, self.rates, strict=True)) / 1e6

    @property
    def reserve(self) -> float:
        return (99000 * self.rates[2] + OUTPUT * self.rates[1]) / 1e6

    @property
    def ceiling(self) -> float:
        return self.cost + (self.calls - self.receipts) * self.reserve


def model_for(name: str, meter: Meter) -> PrivateChatAnthropic:
    model, _, effort = name.partition(":")
    return PrivateChatAnthropic(
        model=model,
        api_key=os.environ["ANTHROPIC_API_KEY"],
        max_tokens=OUTPUT,
        temperature=None,
        streaming=True,
        max_retries=0,
        callbacks=[meter],
        thinking={"type": "adaptive"},
        output_config={"effort": effort} if effort else None,
    )


async def compare(folder: Path) -> None:
    cases = load()
    if not callable(getattr(client_ui, "plan_order", None)):
        raise RuntimeError("Falta el contrato plan_order en esta revisión")
    views = [snapshot(c, cases) for c in cases]
    folder.mkdir(exist_ok=True, parents=True)
    meters = {name: Meter(name) for name in RATES}
    results = {name: [] for name in RATES}
    models = {name: model_for(name, meter) for name, meter in meters.items()}

    def ceiling() -> float:
        return sum(m.ceiling for m in meters.values())

    def save() -> bool:
        passed = True
        lines = [
            "# Agentic Wellness · C1",
            f"Coste medido USD {sum(m.cost for m in meters.values()):.6f}. "
            f"Con reserva de uso pendiente USD {ceiling():.6f}.",
            "Tokens en orden de entrada sin caché, salida, escritura a 5 min y lectura.",
        ]
        for name, rows in results.items():
            meter = meters[name]
            if not rows:
                passed = False
                continue
            text, ok = report(rows, name)
            complete = len(rows) == len(cases)
            passed = passed and ok and complete and meter.receipts == meter.calls
            lines.extend(
                [
                    text,
                    breakdown(cases, rows, views),
                    "Completo" if complete and meter.receipts == meter.calls else "Parcial",
                    f"USD {meter.cost:.6f}, recibos {meter.receipts}/{meter.calls}, "
                    f"tokens {meter.tokens}. Casos {len(rows)}/{len(cases)}.",
                ]
            )
            (folder / (name.replace(":", "-") + ".json")).write_text(
                json.dumps([asdict(r) for r in rows]), "utf8"
            )
        (folder / "README.md").write_text("\n\n".join(lines), "utf8")
        (folder / "costs.json").write_text(
            json.dumps(
                {
                    name: {
                        "tokens": m.tokens,
                        "rates": m.rates,
                        "calls": m.calls,
                        "receipts": m.receipts,
                        "usd": m.cost,
                        "ceiling": m.ceiling,
                    }
                    for name, m in meters.items()
                },
                indent=2,
            ),
            "utf8",
        )
        return passed

    for start in range(0, len(cases), 6):
        for name, model in models.items():
            rows = results[name]
            meter = meters[name]
            # Las decisiones inválidas cuentan como errores de intención. Solo un lote
            # completo sin recibos de uso detiene las solicitudes del modelo.
            if rows and not meter.receipts:
                continue
            size = min(6, len(cases) - start)
            if ceiling() + size * meter.reserve > LIMIT:
                save()
                raise SystemExit("Presupuesto agotado")
            meter.calls += size
            # Una llamada al planificador real por orden. El cliente se limita a este lote.
            with patch.object(client_ui, "get_chat_model", return_value=model):
                rows.extend(
                    await asyncio.gather(
                        *(evaluate(cases[i], views[i]) for i in range(start, start + size))
                    )
                )
            save()
            print(
                name,
                len(rows),
                sum(r.success for r in rows),
                meter.receipts,
                meter.cost,
                round(ceiling(), 4),
                rows[-1].error,
                flush=True,
            )
    if not save():
        print("Objetivo incumplido o ejecución incompleta. Consultar results/README.md.")
        raise SystemExit(1)


async def main() -> None:
    if (
        os.getenv("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or os.getenv("GITHUB_ACTIONS") != "true"
    ):
        raise SystemExit("Solo ejecución manual de GitHub Actions")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Falta la configuración del proveedor")
    await compare(Path("results"))


if __name__ == "__main__":
    asyncio.run(main())
