"""Reanuda objetivos desde los argumentos firmados, nunca desde el texto del dispositivo."""

import re

from app.vita.routing import normalize
from app.voice.order import ROUTES
from app.voice.order_targets import TARGETS, restricted_control

_LOCAL = {"plan_back", "minimize_bubble"}


# El mismo botón cambia de nombre según el estado guardado y el idioma de la app.
_NOTICES = {
    "vita_notices_on": {"Activar avisos de Vita", "Turn on Vita notifications"},
    "vita_notices_off": {"Desactivar avisos de Vita", "Turn off Vita notifications"},
}
_NOTICES_START = {f"wellness-notifications|{goal}": goal for goal in _NOTICES}


def _shows(view: dict, names: set[str]) -> bool:
    return any(
        isinstance(node, dict) and not node.get("dataOnly") and node.get("name") in names
        for node in view.get("nodes") or []
    )


def notices_reply(history: list, english: bool) -> str | None:
    """Qué pasó con los avisos de Vita. El permiso final siempre lo da la persona."""
    goal = _NOTICES_START.get(history[0][0].get("value"))
    args, result = history[-1]
    status = result.get("status")
    if not goal or status not in ("observed", "changed"):
        return None
    turning_on = goal == "vita_notices_on"
    if args.get("action") == "tap":
        if turning_on:
            return (
                "Almost there. Tap Allow notifications to finish."
                if english
                else "Ya casi. Toca «Permitir avisos» para terminar."
            )
        return (
            "I tapped turn off. Check on screen that it's off."
            if english
            else "Toqué desactivar. Mira en la pantalla que haya quedado apagado."
        )
    other = _NOTICES["vita_notices_off" if turning_on else "vita_notices_on"]
    if _shows(result.get("view") or {}, other):
        if english:
            return f"Vita notifications are already {'on' if turning_on else 'off'}."
        return f"Los avisos de Vita ya están {'activados' if turning_on else 'apagados'}."
    return (
        "I couldn't find that switch. Look for Vita notifications on this screen."
        if english
        else "No encontré ese botón. Búscalo en esta pantalla, en «Vita me puede escribir»."
    )


def _matches(goal: str, node: dict) -> bool:
    target = TARGETS[goal]
    name = node.get("name")
    if goal in _NOTICES:
        return (
            name in _NOTICES[goal]
            and node.get("role") == "button"
            and node.get("risk") == "confirm"
        )
    if goal in {"read_notifications", "mark_read"}:
        return (
            name == target.label
            and node.get("role") == "button"
            and node.get("risk") == ("free" if goal == "read_notifications" else "confirm")
        )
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


def _seek_scroll(history: list, view: dict) -> dict | None:
    """Avanza únicamente sobre un panel observado que progresa en la misma pantalla."""
    if len(history) > 5 or history[-1][1].get("remaining", 0) < 2:
        return None
    previous = -1
    for _, result in history:
        page = result.get("view")
        if (
            not isinstance(page, dict)
            or page.get("screen") != view.get("screen")
            or not isinstance(page.get("nodes"), list)
        ):
            return None
        scrolls = [
            n for n in page["nodes"] if isinstance(n, dict) and n.get("role") == "scroll"
        ]
        if len(scrolls) != 1:
            return None
        position = scrolls[0].get("position")
        if type(position) is not int or position <= previous:
            return None
        previous = position
    node = scrolls[0]
    ref = node.get("ref")
    if (
        node.get("risk") != "free"
        or node.get("dataOnly")
        or node.get("disabled")
        or restricted_control(node)
        or not isinstance(ref, str)
        or not 0 < len(ref) <= 48
        or sum(isinstance(n, dict) and n.get("ref") == ref for n in view["nodes"]) != 1
    ):
        return None
    return {"action": "scroll", "ref": ref, "value": "down"}


def _language(text: str) -> str | None:
    """El destino debe venir de la orden del usuario, nunca de la vista o del idioma hablado."""
    words = set(re.findall(r"\w+", normalize(text)))
    if words & {"no", "not", "never", "dont", "cancel", "cancela", "don"}:
        return None
    english = bool(words & {"english", "ingles"})
    spanish = bool(words & {"spanish", "espanol", "castellano"})
    if english == spanish:
        return None
    return "en" if english else "es"


def resume(history: list, view: dict, *, text: str = ""):
    """None detiene el turno. NotImplemented solicita resolver contra la vista actual."""
    initial = history[0][0]
    if initial.get("action") != "observe" or not initial.get("value"):
        return NotImplemented
    screen, _, pending = initial["value"].partition("|")
    goals = pending.split(",")
    inbox = pending in {"read_notifications", "mark_read"}
    if not inbox and any(goal in {"read_notifications", "mark_read"} for goal in goals):
        return None
    if pending == "mark_read":
        # La pantalla inicial es Preferencias. Solo la bandeja puede ofrecer un aviso único.
        goals = ["read_notifications", "mark_read"]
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
    seek_week = goals == ["vitals_week"]
    seek_first = goals == ["protocol_detail"]
    language = _language(text) if goals == ["language_change"] else None
    if "language_change" in goals and not language:
        return None
    index = 0
    for args, result in history:
        if args["action"] == "observe":
            if result.get("status") != "observed":
                return None
            continue
        if result.get("status") != "changed":
            return None
        if (
            (seek_week or seek_first or language)
            and args["action"] == "scroll"
            and args.get("value") == "down"
        ):
            continue
        if args["action"] != TARGETS[goals[index]].action:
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
        if inbox:
            return None
        if goals[index] in _NOTICES:
            if len(goals) != 1 or any(_shows(view, names) for names in _NOTICES.values()):
                # Ya está como se pidió, o el botón no se puede usar.
                return None
            offset = view.get("next")
            if type(offset) is int and history[-1][0].get("offset", 0) < offset <= 4096:
                return {"action": "observe", "offset": offset}
            # La preferencia se consulta al abrir la pantalla: puede faltar en la primera vista.
            waits = sum(args["action"] == "observe" and "offset" not in args for args, _ in history)
            return {"action": "observe"} if waits < 3 else None
        if seek_first:
            if len(history) != 1 or view.get("next"):
                return None
            return _seek_scroll(history, view)
        if (
            (seek_week or language)
            and history[-1][0].get("offset", 0) == 0
            and not view.get("next")
        ):
            return _seek_scroll(history, view)
        offset = view.get("next")
        if type(offset) is int and history[-1][0].get("offset", 0) < offset <= 4096:
            return {"action": "observe", "offset": offset}
        # Nunca sustituir un control oculto por una acción sugerida por terceros.
        if language:
            return None
        if local or not any(isinstance(n, dict) and not n.get("dataOnly") for n in view["nodes"]):
            return None
        return NotImplemented
    if len(nodes) != 1:
        return None
    node = nodes[0]
    if language and (
        node.get("risk") != "confirm" or node.get("value") != ("es" if language == "en" else "en")
    ):
        return None
    if seek_week and (node.get("role") != "tab" or node.get("risk") != "free"):
        return None
    if seek_first and (
        node.get("role") != "button"
        or node.get("risk") != "free"
        or node.get("expanded") != "false"
    ):
        return None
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
    if language or target.value:
        gesture["value"] = language or target.value
    return gesture
