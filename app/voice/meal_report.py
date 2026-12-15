"""Relato de una comida ya hecha. Evita una decisión del modelo y nunca guarda nada.

Solo resuelve frases completas e inequívocas. Con otra petición, negación, molestia o
medicamento en la misma frase devuelve None y decide el planificador.
"""

import re
from typing import NamedTuple

from app.vita.routing import normalize

_MOMENTS = {
    "des": r"desayuno|breakfast",
    "alm": r"almuerzo|lunch",
    "mer": r"merienda|snack",
    "cen": r"cena|dinner|supper",
}
_LEAD = r"(?:(?:oye|hey|hola|vita|hoy|ya|pues|eh|today|just) )*"
_VERBS = {
    "des": r"(?:ya )?desayune",
    "alm": r"(?:ya )?almorce",
    "mer": r"(?:ya )?merende",
    "cen": r"(?:ya )?cene",
    "": r"(?:me )?comi|he comido|acabo de comer|i (?:just )?ate|i(?:'ve| have) (?:just )?eaten",
}
_EATEN = re.compile(r"\b(?:" + "|".join(_VERBS.values()) + r")\b")
_REPORT = re.compile(
    _LEAD + "(?:" + "|".join(f"(?P<v{k or 'x'}>{v})" for k, v in _VERBS.items()) + r")(?P<food>.*)"
)
_WHEN = re.compile(
    r"(?:(?:en|de|para|al|a|for|at|fue|it was|was) )*(?:(?:el|la|mi|my|the|un|una|a) )?(?:"
    + "|".join(f"(?P<{k}>{v})" for k, v in _MOMENTS.items())
    + ")"
)
_VAGUE = re.compile(r"(?:algo|something|hoy|today|ya|already|just now)?")
# Cualquier señal de otra intención deja la frase completa en manos del planificador.
_OTHER = re.compile(
    r"\b(?:no|nada|nunca|not|nothing|never|me|se|que|pero|but|porque|because|cuando|when|si|if|"
    r"luego|despues|entonces|then|after|antes|before|quiero|want|puedo|debo|can|should|"
    r"abre\w*|abrir|open|llev\w+|take|ve|ir|go|muestra\w*|show|borra\w*|delete|"
    r"registr\w+|anot\w+|apunt\w+|guard\w+|log|record|save|"
    r"ejercicio|entren\w+|exercise|workout|agua|water|tome|bebi|drank|took|"
    r"pastill\w*|medic\w+|pills?|dosis|dose|insulina|insulin|suplement\w+|supplement\w*|"
    r"mal|bien|mucho|demasiado|poco|bad|sick|too|much|feel\w*|siento|senti\w*|duele|dolor|pain|"
    r"alerg\w+|allerg\w+|nause\w+|vomit\w+|mareo|ayer|yesterday|anoche|last)\b"
)


# «Registra mi desayuno», «anota que comí…». La orden no añade ninguna otra intención.
_COMMAND = re.compile(
    _LEAD + r"(?:(?:please|por favor|quiero|puedes|i want to|can you) )?"
    r"(?:registr(?:a|ar|o)|anot(?:a|ar)|apunt(?:a|ar)|guard(?:a|ar)|log|record|add|save)(?:me)? "
)
_NAMED = re.compile(
    r"(?:(?:mi|el|la|un|una|my|the|a) )?(?:" + "|".join(
        f"(?P<{k}>{v})" for k, v in _MOMENTS.items()
    ) + r")(?:(?::| (?:de hoy|today)\b:?| (?:de|con|fue|of|with|was)\b)? (?P<food>.+))?"
)


class MealReport(NamedTuple):
    meal_code: str
    food: str


def mentions_eating(text: str) -> bool:
    """Para elegir la pregunta cuando el planificador ya pidió una aclaración."""
    return _EATEN.search(normalize(text)) is not None


def meal_report(text: str) -> MealReport | None:
    spoken = normalize(text).strip().rstrip(".!")
    if len(spoken) > 160 or re.search(r"[^\w\s,:']", spoken):
        return None
    spoken = " ".join(re.sub(r"\s*([,:])\s*", r"\1 ", spoken).split())
    spoken = re.sub(r"[ ,]*\b(?:por favor|please)$", "", spoken)
    if command := _COMMAND.match(spoken):
        order = re.sub(r"^(?:que|that)[ :]+", "", spoken[command.end() :])
        if named := _NAMED.fullmatch(order):
            food = (named["food"] or "").strip()
            if _OTHER.search(food):
                return None
            return MealReport(next(k for k in _MOMENTS if named[k]), food)
        spoken = order
    had = re.fullmatch(_LEAD + r"i (?:just )?had (.+)", re.sub(r"^vita, ", "", spoken))
    if had and len(list(_WHEN.finditer(had[1]))) == 1:
        # «I had» solo habla de comida si nombra cuál.
        spoken = f"i ate {had[1]}"
    if not _EATEN.match(spoken):
        # «Vita, hoy, comí…»: solo sobran las comas anteriores al verbo.
        lead = re.match(r"(?:\w+, )*", spoken)
        spoken = lead[0].replace(",", "") + spoken[lead.end() :]
    match = _REPORT.fullmatch(spoken)
    if not match or (match["food"] and not match["food"].startswith(" ")):
        return None
    food = match["food"].strip()
    if _OTHER.search(food):
        return None
    code = next((k for k in _MOMENTS if match[f"v{k}"]), "")
    moments = list(_WHEN.finditer(food))
    if moments:
        named = next(k for k in _MOMENTS if moments[0][k])
        if len(moments) > 1 or (code and code != named):
            return None
        code = named
        food = (food[: moments[0].start()] + food[moments[0].end() :]).strip()
    food = food.strip(" ,:")
    return MealReport(code, "" if _VAGUE.fullmatch(food) else food)


def meal_moment(text: str) -> str:
    """Respuesta completa a la pregunta anterior. Nunca extrae el dato de otra petición."""
    spoken = " ".join(re.findall(r"\w+", normalize(text)))
    match = _WHEN.fullmatch(spoken)
    return next((k for k in _MOMENTS if match[k]), "") if match else ""
