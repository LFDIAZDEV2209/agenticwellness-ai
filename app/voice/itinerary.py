"""Reanuda objetivos desde los argumentos firmados, nunca desde el texto del dispositivo."""

from app.voice.order import ROUTES
from app.voice.order_targets import TARGETS, restricted_control

_LOCAL = {"plan_back", "minimize_bubble"}


def _matches(goal: str, node: dict) -> bool:
    target = TARGETS[goal]
    name = node.get("name")
    if target.action == "scroll":
        return node.get("role") == "scroll" and node.get("risk") == "free"
    if goal == "plan_back":
        return (
            node.get("risk") == "free"
            and isinstance(name, str)
            and (name in {"Volver", "Atrás", "Back"} or name.startswith(("Volver a ", "Back to ")))
        )
    if goal == "protocol_reminder":
        return node.get("role") in {"switch", "checkbox"} and name in {
            target.label,
            "Recordatorio del protocolo",
            "Protocol reminder",
        }
    return name == target.label


def first_observation(decision: dict) -> dict | None:
    steps = decision["steps"]
    if steps[0].get("type") == "navigate":
        steps = steps[1:]
    if not steps or any("goal" not in step for step in steps):
        # Reservar los lotes tipados y lecturas al grafo autorizado.
        return None
    ids = [step["goal"] for step in steps]
    if any(key not in TARGETS for key in ids):
        return {"action": "observe"}
    first = TARGETS[ids[0]]
    destination = decision["screen"]
    if len(ids) == 1 and ids[0] in _LOCAL:
        # Sin destino: observar la pantalla actual sin crear historial artificial.
        return {"action": "observe", "value": "|" + ids[0]}
    if first.action in {"back", "close"} or any(key.startswith("sos_") for key in ids):
        return {"action": "observe"}
    if destination not in ROUTES or any(TARGETS[key].screen != destination for key in ids):
        return {"action": "observe"}
    # No transmitir borradores, valores ni referencias de otras observaciones.
    return {"action": "observe", "value": destination + "|" + ",".join(ids)}


def resume(history: list, view: dict):
    """None detiene el turno. NotImplemented solicita resolver contra la vista actual."""
    initial = history[0][0]
    if initial.get("action") != "observe" or not initial.get("value"):
        return NotImplemented
    screen, _, pending = initial["value"].partition("|")
    goals = pending.split(",")
    local = not screen and pending in _LOCAL
    if local:
        screen = history[0][1].get("view", {}).get("screen")
    if (
        screen not in ROUTES
        or view.get("screen") != screen
        or len(goals) > 5
        or (not local and any(key not in TARGETS or TARGETS[key].screen != screen for key in goals))
    ):
        return None
    index = 0
    for args, result in history:
        if args["action"] == "observe":
            if result.get("status") != "observed":
                return None
            continue
        if result.get("status") != "changed" or args["action"] != TARGETS[goals[index]].action:
            return None
        index += 1
        if index == len(goals):
            return None
    target = TARGETS[goals[index]]
    nodes = [
        node
        for node in view["nodes"]
        if isinstance(node, dict) and not node.get("dataOnly") and _matches(goals[index], node)
    ]
    if not nodes:
        offset = view.get("next")
        if type(offset) is int and history[-1][0].get("offset", 0) < offset <= 4096:
            return {"action": "observe", "offset": offset}
        # Nunca sustituir un control oculto por una acción sugerida por terceros.
        if local or not any(isinstance(n, dict) and not n.get("dataOnly") for n in view["nodes"]):
            return None
        return NotImplemented
    if len(nodes) != 1:
        return None
    node = nodes[0]
    if target.action == "toggle" and node.get("checked") in (True, "true"):
        return None
    ref = node.get("ref")
    if node.get("risk") == "sos":
        return NotImplemented
    if (
        restricted_control(node)
        or node.get("disabled")
        or node.get("risk") not in {"free", "confirm"}
        or not isinstance(ref, str)
        or not 0 < len(ref) <= 48
        or sum(isinstance(n, dict) and n.get("ref") == ref for n in view["nodes"]) != 1
    ):
        return None
    if target.action in {"type", "select"}:
        return NotImplemented
    gesture = {"action": target.action, "ref": ref}
    if target.value:
        gesture["value"] = target.value
    return gesture
