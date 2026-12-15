"""Lectura de suplementos tras enfocar la sección de hoy en una cadena firmada."""

import re

from app.vita.client import read_record
from app.vita.contracts import MedicationsRecord
from app.voice.order_targets import TARGETS

_TARGET = TARGETS["list_supplements"]


def focused_supplements(history: list) -> bool:
    """Solo una orden de consulta, con la referencia observada y el foco confirmado."""
    if len(history) != 2:
        return False
    (start, before), (tap, after) = history
    if (
        start != {"action": "observe", "value": f"{_TARGET.screen}|list_supplements"}
        or before.get("status") != "observed"
        or after.get("status") != "changed"
        or tap.get("action") != "tap"
    ):
        return False
    for result, focused in ((before, False), (after, True)):
        view = result.get("view")
        if not isinstance(view, dict) or view.get("screen") != _TARGET.screen:
            return False
        nodes = view.get("nodes")
        if not isinstance(nodes, list) or not all(isinstance(n, dict) for n in nodes):
            return False
        matches = [n for n in nodes if n.get("name") == _TARGET.label]
        if len(matches) != 1:
            return False
        node = matches[0]
        if (
            node.get("role") != "heading"
            or node.get("risk") != "free"
            or node.get("dataOnly")
            or node.get("disabled")
            or node.get("focused") is not focused
        ):
            return False
        if not focused and (
            not tap.get("ref")
            or tap["ref"] != node.get("ref")
            or sum(n.get("ref") == tap["ref"] for n in nodes) != 1
        ):
            return False
    return True


def summary(data: MedicationsRecord, english: bool) -> str:
    """El contrato interno ya limita los tratamientos a activos y vigentes hoy."""
    names = [t.name.strip() for t in data.treatments if t.product_type == "supplement"]
    if not names:
        return "No active supplements today." if english else "Hoy no tienes suplementos activos."
    # No interpolar texto libre largo ni marcado en la síntesis.
    if any(not re.fullmatch(r"[\w +().%-]{1,48}", name) for name in names) or len(names) > 5:
        return (
            f"Active supplements today: {len(names)}. You can review them on screen."
            if english
            else f"Suplementos activos hoy: {len(names)}. Puedes revisarlos en pantalla."
        )
    return (
        ("Active supplements today: " if english else "Suplementos activos hoy: ")
        + ", ".join(names)
        + "."
    )


async def supplement_reply(user_id: str, english: bool) -> str:
    result = await read_record("medications", user_id)
    if result.status in ("ok", "empty") and isinstance(result.data, MedicationsRecord):
        return summary(result.data, english)
    return (
        "I could not verify your supplements." if english else "No pude verificar tus suplementos."
    )
