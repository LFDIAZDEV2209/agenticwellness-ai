"""Lecturas del plan vigente. Solo se pronuncian etiquetas de códigos conocidos."""

from typing import Literal

from app.vita.client import read_context
from app.vita.contracts import ContextEnvelope
from app.voice.itinerary import resume
from app.voice.order_targets import TARGETS

PlanScope = Literal["plan_goal", "plan_pace"]
_GOAL = {
    "bajar": ("bajar de peso", "lose weight"),
    "masa": ("subir masa muscular", "gain muscle"),
    "def": ("definir", "improve muscle definition"),
}
_PACE = {"s": ("suave", "gentle"), "m": ("moderado", "moderate"), "max": ("intenso", "intense")}


def focused_scope(history: list) -> PlanScope | None:
    """Exige una observación firmada, el toque de su referencia y el foco en la misma sección."""
    if len(history) != 2:
        return None
    (start, before), (tap, after) = history
    if after.get("status") != "changed" or tap.get("action") != "tap":
        return None
    for goal, role, scope in (
        ("current_goal", "group", "plan_goal"),
        ("explain_pace", "list", "plan_pace"),
    ):
        target = TARGETS[goal]
        if start.get("value") != f"{target.screen}|{goal}":
            continue
        for result, focused in ((before, False), (after, True)):
            view = result.get("view")
            if not isinstance(view, dict) or view.get("screen") != target.screen:
                return None
            nodes = view.get("nodes")
            if not isinstance(nodes, list) or not all(isinstance(n, dict) for n in nodes):
                return None
            matching = [n for n in nodes if n.get("name") == target.label]
            if len(matching) != 1:
                return None
            node = matching[0]
            if (
                node.get("role") != role
                or node.get("risk") != "free"
                or node.get("focused") is not focused
                or node.get("disabled")
                or node.get("dataOnly")
            ):
                return None
            if not focused and resume(history[:1], view) != tap:
                return None
        return scope
    return None


async def plan_reply(scope: PlanScope, user_id: str, english: bool) -> str:
    answer = describe_plan(scope, await read_context(scope, user_id), english)
    return answer or ("I could not verify your plan." if english else "No pude verificar tu plan.")


def describe_plan(scope: PlanScope, result: ContextEnvelope, english: bool) -> str | None:
    data = result.data if result.status == "ok" else None
    if isinstance(data, dict) and scope == "plan_goal" and set(data) == {"goal"}:
        goal = data["goal"]
        if isinstance(goal, str) and goal in _GOAL:
            label = _GOAL[goal][int(english)]
            return f"Your current goal is to {label}." if english else f"Tu meta actual es {label}."
    if isinstance(data, dict) and scope == "plan_pace" and set(data) == {"paceToday", "paceNext"}:
        now, following = data["paceToday"], data["paceNext"]
        if all(isinstance(code, str) and code in _PACE for code in (now, following)):
            a, b = (_PACE[code][int(english)] for code in (now, following))
            if a == b:
                return (
                    f"Your pace is {a}. There is no change scheduled for tomorrow."
                    if english
                    else f"Tu ritmo es {a}. No hay cambio previsto para mañana."
                )
            return (
                f"Your pace is {a} today and {b} starting tomorrow."
                if english
                else f"Hoy tu ritmo es {a} y desde mañana será {b}."
            )
    return None
