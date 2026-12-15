"""Protege la intención de navegar frente a una captura sugerida por el modelo."""

import re

from app.vita.routing import normalize

_DESTINATION = r"(?:alimentacion|nutricion|dieta|comidas?|lo de comer|food|diet|nutrition|meals?)"
_OPEN = re.compile(
    rf"(?:(?:primero |first )?(?:abre|abrir|ir a|ve a|vamos a|llevame a|open|go to|take me to) "
    rf"(?:(?:la|mi|my|the) )?{_DESTINATION}|(?:primero|first) {_DESTINATION}|{_DESTINATION} first)"
)


def starts_with_diet_route(text: str) -> bool:
    """Solo la primera petición completa, sin interpretar el resto del itinerario."""
    words = " ".join(re.findall(r"\w+", normalize(text)))
    first = re.split(r" (?:y|luego|despues|and|then) ", words, maxsplit=1)[0]
    return _OPEN.fullmatch(first) is not None
