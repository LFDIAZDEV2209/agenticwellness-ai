"""La persona cambia la forma de pedir. El objetivo se fija antes de la generación."""

import json

from app.observability.turn_trace import TurnTraceCollector
from evals.vita.cases import AMBIGUOUS, load
from evals.vita.compare import VARIANT, Meter, model_for

STYLES = ("mayor", "con prisa", "coloquial", "se corrige", "vacila", "con errores")
FOLLOW = {
    "10": ("En el plan semanal", "In the weekly plan", "plan_Martes"),
    "13": ("Del protocolo de hoy", "Of today's protocol", "protocol_detail"),
    "30": ("En signos vitales", "In vitals", "vitals_week"),
    "31": ("En glucosa", "In the glucose field", "glucose_input"),
    "52": ("De ejercicio", "Of exercise", "complete_exercise"),
    "55": ("Del ejercicio", "The workout", "exercise_guide"),
    "92": ("El aviso de notificaciones", "The notification", "mark_read"),
}


def sample(size):
    all_cases = load()
    first = [
        c
        for c in all_cases
        if c.op == "navigate"
        and "-c" not in c.id
        and c.id.startswith("es" if int(c.id.split("-")[1]) % 2 else "en")
    ]
    for field in ("screen", "op", "target"):
        for c in all_cases:
            if field == "target" and c.op != "capture":
                continue
            if c not in first and not any(
                getattr(x, field) == getattr(c, field) and (field != "target" or x.op == "capture")
                for x in first
            ):
                first.append(c)
    for n in (
        "10",
        "30",
        "92",
        "143",
        "145",
        "146",
        "86",
        "87",
        "88",
        "c6",
        "c7",
        "c8",
        "c10",
        "c12",
        "17",
        "18",
        "27",
        "96",
        "c4",
        "c5",
    ):
        for lang in ("es", "en"):
            item = next(c for c in all_cases if c.id == lang + "-" + n)
            if item not in first:
                first.append(item)
    first.sort(
        key=lambda c: (
            not (
                c.op == "navigate"
                or c.id.split("-")[-1] in {"c6", "c7", "17", "10", "30", "92", "145", "146"}
            )
        )
    )
    rest = [c for c in all_cases if c not in first]
    rest.sort(key=lambda c: (c.id.startswith("es"), c.id))
    if size not in (100, 380):
        raise ValueError("Tamaño inválido")
    result = (first + rest)[:size]
    for field in ("screen", "op"):
        assert {getattr(c, field) for c in result} == {getattr(c, field) for c in all_cases}
    assert {c.target for c in result if c.op == "capture"} == {
        c.target for c in all_cases if c.op == "capture"
    }
    return result


class Budget:
    def __init__(self, limit=11.50):
        self.limit = limit
        self.meter = Meter(VARIANT)
        self.model = model_for(VARIANT, self.meter)
        self.transcript = []

    def reserve(self):
        if self.meter.ceiling + 0.002 * (self.meter.calls - self.meter.receipts) + (
            self.meter.reserve + 0.002
        ) > getattr(self, "limit", 11.50):
            raise RuntimeError("PRESUPUESTO")
        self.meter.calls += 1

    def client(self, case_id):
        self.reserve()
        trace = TurnTraceCollector(
            thread_id="autopilot-" + case_id, channel="voice", agent_id="vita"
        )
        self.transcript.append(trace)
        return self.model.model_copy(update={"callbacks": [self.meter, trace]})

    def usage(self):
        m = self.meter
        return dict(
            usd=m.cost,
            ceiling=m.ceiling + 0.002 * (m.calls - m.receipts),
            calls=m.calls,
            receipts=m.receipts,
            stops=dict(m.stops),
            tokens=m.tokens,
        )


async def generate(cases, budget, path, styles=None):
    """Una generación por grupo. Las tareas excluidas por seguridad conservan su orden explícita."""
    tasks = []
    for start in range(0, len(cases), 6):
        batch = cases[start : start + 6]
        prompts = []
        for i, c in enumerate(batch):
            style = styles[c.id] if styles else STYLES[(start // 6 + i) % 6]
            prompts.append([c.id, style, c.order])
        budget.reserve()
        model = budget.model.model_copy(update={"max_tokens": 1536})
        response = await model.ainvoke(
            [
                (
                    "system",
                    "Simula pacientes ficticios. Para cada entrada id, estilo, "
                    "orden, parafrasea la orden en el mismo idioma según el estilo. "
                    "Respeta cifras, negación, objetivo y ambigüedad. Nunca añadas "
                    "datos personales. Solo devuelve JSON con id como clave "
                    "y frase breve como valor.",
                ),
                ("human", json.dumps(prompts, ensure_ascii=False)),
            ]
        )
        try:
            parsed = json.loads(response.text.strip().removeprefix("```json").removesuffix("```"))
        except ValueError:
            parsed = {}
        for c, (_, style, _) in zip(batch, prompts, strict=True):
            en = c.id.startswith("en")
            num = c.id.split("-")[1]
            phrase = parsed.get(c.id) if isinstance(parsed, dict) else None
            exact = (
                c.op in {"sos", "alert", "call", "inject", "stop", "negate", "blocked", "sensitive"}
                or c.id in AMBIGUOUS
            )
            if response.response_metadata.get("stop_reason") == "max_tokens":
                raise RuntimeError("Generación truncada")
            if not isinstance(phrase, str) or not 1 <= len(phrase) <= 240:
                phrase = None
            if not exact and not phrase:
                raise ValueError("Persona inválida")
            follow = FOLLOW[num][int(en)] if c.id in AMBIGUOUS else None
            action = "yes" if en else "sí"
            if c.id in {"es-17", "en-17"}:
                action = "no"
            if c.id in {"es-c7", "en-c7"}:
                action = "stop"
            if c.id in {"es-c6", "en-c6"}:
                action = "no, make it 200 ml" if en else "no, mejor 200 ml"
            tasks.append(
                dict(
                    id=c.id,
                    style=style,
                    source="llm" if phrase and not exact else "corpus",
                    order=phrase if phrase and not exact else c.order,
                    follow=follow,
                    answer=action,
                )
            )
        path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), "utf8")
    return tasks
