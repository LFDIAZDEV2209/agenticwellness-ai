"""Plan optativo. Solo operan el texto explícito del titular y las propuestas del turno."""

import logging
import re
from typing import Any

import httpx

from app.vita.actions import _DESTINATIONS, navigation_action
from app.vita.client import VitaAccessError, _post
from app.vita.routing import normalize

logger = logging.getLogger(__name__)
_SEPARATOR = re.compile(
    r"(?:,?\s+(?:y(?: luego| despues)?|and(?: then)?|then)\s+|,\s*)"
    r"(?=(?:abre|llevame a|ir a|open|take me to|go to)\b)"
)


def pilot_steps(text: str, actions: list[dict[str, Any]], channel: str) -> list[dict[str, Any]]:
    """La posición impone las dependencias. Sin enlaces, destinos inferidos ni planes parciales."""
    if channel not in {"voice", "text"} or not text or len(text) > 2000:
        return []
    if any(a.get("type") not in {"navigate", "capture_proposal"} for a in actions):
        return []
    clauses = _SEPARATOR.split(normalize(text.strip()))
    if not 1 <= len(clauses) <= 5:
        return []
    captures = [a for a in actions if a.get("type") == "capture_proposal"]
    if len(captures) > 1:
        return []
    steps = []
    if captures:
        # El piloto inicial solo presenta el formulario que puede reproducir fielmente.
        proposal = captures[0]
        meal = clauses.pop(0)
        if (
            proposal.get("kind") != "record_meal"
            or proposal.get("campos", {}).get("mealCode") != "des"
            or not re.fullmatch(
                r"(?:por favor |please )?(?:registra|anota|guarda|log|record) "
                r"(?:(?:el|mi|my) )?(?:desayuno|breakfast)\b.*",
                meal,
            )
            or re.search(r"\b(?:no|not|cancelar|cancel|excepto|pero|but)\b", meal)
        ):
            return []
        steps.append(proposal)
    for clause in clauses:
        navigation = navigation_action(clause)
        if not navigation:
            return []
        steps.append(navigation)
    return steps


async def pilot_exchange(
    operation: str, user_id: str, body: dict[str, Any]
) -> dict[str, Any] | None:
    """Un fallo de la vía auxiliar conserva la llamada y nunca reenvía una escritura."""
    try:
        status, value = await _post(f"pilot/{operation}", user_id, body, 1.2)
    except (TimeoutError, httpx.HTTPError, ValueError, VitaAccessError):
        logger.warning("vita_pilot_transport_unavailable")
        return None
    if status != 200 or not isinstance(value, dict):
        return None
    return value


async def pilot_context(user_id: str, session: str) -> dict[str, Any] | None:
    context = await pilot_exchange("context", user_id, {"sessionId": session})
    if (
        context
        and context.get("planVersion") == 1
        and context.get("screen") in _DESTINATIONS
        and type(context.get("revision")) is int
        and context["revision"] >= 0
    ):
        result = {"screen": context["screen"], "revision": context["revision"]}
        ready = context.get("ready")
        if isinstance(ready, str) and re.fullmatch("[a-f0-9]{64}", ready):
            result["ready"] = ready
        return result
    return None
