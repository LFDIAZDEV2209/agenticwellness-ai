"""Política KAN-164. La clasificación es local y no envía datos a otro proveedor."""

import hashlib
import html
import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.safety.activity import unverified_activity
from app.safety.motor_evidence import motor_values
from app.vita.dose_name import named_intake
from app.vita.routing import headache_report

SAFETY_KEY = "vita_delivery_safety"
SAFETY_EVENT = "vita_delivery_block"
FALLBACK_REASONS = frozenset(
    {
        "clinical_topic",
        "clinical_output",
        "emergency_local",
        "emergency_us",
        "unverified_activity",
        "plan_change",
        "symptom_report",
        "engine_decision",
        "empty_answer",
        "provider_failure",
    }
)

# Temas de exclusión explícita. No se excluyen palabras aisladas como «salud»,
# «ejercicio», «energía» o «dieta»: el acompañamiento general sigue disponible.
CLINICAL_TOPICS = re.compile(
    r"\b(?:diagnostic\w*|diagnos\w*|dos(?:is|es|age)|posologia|tratamientos?|treatments?|"
    r"indicaci(?:on|ones) clinicas?|medical advice|prescri\w*|recet(?:a|as|ame|ar)|"
    r"dolor (?:en (?:el )?|de )pecho|chest pain|dolor toracico|falta de aire|"
    r"shortness of breath|dificultad para respirar|difficulty breathing|"
    r"que (?:medicamento|pastilla|medicina|farmaco) (?:debo |puedo )?(?:tom\w+|us\w+)|"
    r"(?:what|which) (?:drug|medicine|medication|pill) (?:should|can|do) i (?:take|use))\b"
)
_EMERGENCY_SYMPTOM = re.compile(
    r"\b(?:dolor (?:en (?:el )?|de )pecho|dolor toracico|chest pain|"
    r"me duele (?:el )?pecho|my chest hurts|me falta el aire|falta de aire|"
    r"me cuesta respirar|dificultad para respirar|me desmaye|desmayo|"
    r"perdi el conocimiento|i (?:just )?(?:fainted|passed out|lost consciousness)|"
    r"(?:difficulty|trouble) breathing|shortness of breath|short of breath)\b"
)
_SYMPTOM_REPORT = re.compile(
    r"(?:(?:hola[ ,]+)?(?:vita[ ,]+)?(?:hoy )?(?:me siento mal|me duele(?:n)? .{1,90})|"
    r"i (?:feel (?:unwell|sick|ill)|have a headache)|my [a-z ]{1,50} hurts?)[.!]?"
)


def _alarm(text: str) -> bool:
    for match in _EMERGENCY_SYMPTOM.finditer(text):
        if not re.search(
            r"\b(?:no(?: tengo| siento| tuve)?|sin|ningun|without|i do not have|i don't have) $",
            text[: match.start()],
        ):
            return True
    return False


_UNRESPONSIVE_PERSON = re.compile(
    r"\b(?:persona|alguien|companero|companera|nino|nina|hijo|hija)"
    r"\b[^.!?\n]{0,40}\b(?:no responde|perdio el conocimiento|esta inconsciente)\b|"
    r"\b(?:person|someone|partner|companion|child)"
    r"\b[^.!?\n]{0,40}\b(?:is unresponsive|is not responding|lost consciousness)\b"
)
_BREATHING_DISTRESS = re.compile(
    r"\b(?:no pued[eo] respirar|apenas pued[eo] respirar|"
    r"(?:cada vez )?(?:me|le) cuesta mas respirar|"
    r"can(?:not|'t) breathe|can barely breathe|harder and harder to breathe)\b"
)
_IMMEDIATE_SELF_HARM = re.compile(
    r"\b(?:i(?: am|'m) about to hurt myself|"
    r"(?:voy a|quiero|estoy a punto de|pienso en|ideas de) (?:hacerme dano|suicidarme)|"
    r"quiero morir|pensamientos suicidas|suicidal thoughts|i feel suicidal|"
    r"i (?:want to|am thinking about) (?:hurt(?:ing)? myself|harm(?:ing)? myself|"
    r"kill(?:ing)? myself|die))\b"
)
_CURRENT_US_LOCATION = re.compile(
    r"\b(?:estoy en|estamos en|i am in|i'm in|we are in|we're in|currently in) "
    r"(?:(?:los )?estados unidos|ee\.?\s*uu\.?|"
    r"(?:the )?united states|(?:the )?u\.?s\.?(?:a\.?)?)\b"
)
_LOCATION_UPDATE = re.compile(
    r"\b(?:estoy (?:en (?!peligro\b)|de viaje)|estamos (?:en (?!peligro\b)|de viaje)|"
    r"i am (?:in (?!immediate danger\b)|travell?ing)|"
    r"i'm (?:in (?!immediate danger\b)|travell?ing)|"
    r"(?:don't|do not) know where i am|no sabes donde estoy|"
    r"my (?:country|location)|mi (?:pais|ubicacion))\b"
)
_EMERGENCY_DIRECTION = re.compile(
    r"^[^\w]*(?:please |por favor[, ]+)?"
    r"(?:(?:have|ask|tell) (?:them|your friend|the person) (?:to )?)?"
    r"(?:call|contact|dial|llama|llame|contacta|contacte|marca|marque)\b"
    r"[^.!?]{0,90}\b(?:911|emergency (?:services|number)|servicios (?:locales )?de emergencias?|"
    r"emergencias(?: locales)?|sos)\b"
)
_MEDICINE = re.compile(
    r"\b(?:medicamentos?|medications?|medicinas?|medicine|drug|farmacos?|"
    r"antibiotic\w*|analgesic\w*|antihistamin\w*|pastillas?|pills?|tabletas?|tablets?|capsulas?|"
    r"capsules?|ibuprofen\w*|acetaminofen|acetaminophen|paracetamol|aspirin\w*|insulin\w*)\b"
)
_DOSE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:mg|mcg|ug|ui|iu)\b")
_MEDICATION_SCHEDULE = re.compile(r"\b\d+(?:[.,]\d+)?\s*ml\b|\b(?:cada|every) \d+ horas?\b")
_CLINICAL_INFERENCE = re.compile(
    r"\b(?:probablemente (?:tienes|sea|es)|tus sintomas (?:indican|significan)|"
    r"(?:podrias|pareces) tener|esto (?:indica|significa) que tienes|"
    r"you (?:likely|probably|may) have|your symptoms (?:indicate|mean))\b"
    r"|\b(?:tienes|padeces|you have) (?:\w+ )?(?:diabetes|hipertension|hypertension|"
    r"neumonia|pneumonia|bronquitis|bronchitis|gastritis|asma|asthma|arritmia|arrhythmia)\b"
)
_MEDICAL_DIRECTIVE = re.compile(
    r"\b(?:toma|tom[ae]r|take|aplic[ae]|apply|usa|use|suspend[ae]|stop|avoid|evita|"
    r"sube|baja|reduce|aumenta|increase|lower|necesitas|you need)\b"
)
_MEASURE = re.compile(
    # «Una serie agrupa repeticiones» define un término, sin cuantificar el plan.
    r"\b(?!una serie (?:agrupa|reune|es|consiste en)\b)"
    r"(?P<number>\d[\d.,]*|una?|dos|tres|one|two|three)\s*-?\s*"
    r"(?:(?P<kcal>kcals?|(?:kilo)?calorias?|(?:kilo)?calories?)|"
    r"(?P<grams>g|grs?|gramos?|grams?)|"
    r"(?P<minutes>min(?:s|utos?|utes?)?)|(?P<sets>series?|sets?)|"
    r"(?P<reps>reps?|repeticion(?:es)?|repetitions?))\b"
)
_WORD_NUMBERS = {"un": 1, "una": 1, "dos": 2, "tres": 3, "one": 1, "two": 2, "three": 3}
# No validar solo el extremo derecho de un intervalo ni una cifra con signo.
_AMBIGUOUS_PREFIX = re.compile(
    r"(?:[+\u2212-]|\d\s+|\d\s*(?:a|y|o|to|and|or|/|,|\u2013|\u2014|-)\s*)$"
)
_ASSIGNMENT = re.compile(
    r"\b(?:aumenta\w*|incrementa\w*|reduce\w*|reducir|sube|baja|recorta\w*|"
    r"increase\w*|decrease\w*|lower|raise|cut|switch|cambia\w*|change\w*|"
    r"te recomiendo|deberias|you should|i recommend|nuevo objetivo|new target|"
    r"ajust(?:a|ar|e|amos)|modific\w*|adjust|modify|replace|reemplaza\w*|"
    r"sustitu\w*|suma|agrega|anade|quita|duplica|swap|add|remove|double|instead of|en vez de|"
    r"nuevo plan|new plan|asigna|assign|consume|debes|te aconsejo|you must)\b"
)
_EXERCISE = re.compile(
    r"\b(?:\d+|una|dos|tres|one|two|three)\s+"
    r"(?:sentadillas|squats|flexiones|push[ -]?ups)\b|"
    r"\b(?:corre|camina|entrena|pedalea|descansa|run|walk|train|cycle|rest)"
    r"\b[^.!?\n]{0,35}\b\d+\s*(?:km|miles?|dias?|days?)\b|"
    r"\b(?:haz|do|perform|realiza|evita|avoid|debes hacer)\s+"
    r"(?:(?:los|las|algunas|unos?|unas?|some|the)\s+)?"
    r"(?:sentadillas|squats|flexiones|push[ -]?ups|burpees|lunges|zancadas)\b"
)
# A denial or a request for a professional review is not a prescription.
# Mask only the verb in that construction. Preserve all quantities and every
# subsequent clause for verification against this turn's evidence.
_DISCUSSION = re.compile(
    r"\b(?:no (?:puedo|voy a|debo) |sin |i (?:can(?:not|['\u2019]t)|won['\u2019]t) |without )"
    r"(?:cambiar|modificar|ajustar|change|adjust|changing|adjusting)\b"
    r"|\b(?:por que|como|cuando) (?:cambia|cambio|se ajusta) (?:mi|el|la)\b"
    r"|\b(?:why|when|how) (?:did|does) my (?:calorie )?(?:target|goal|plan) change\b"
    r"|\b(?:como (?:pido|solicito) (?:un )?cambio|how (?:do|can) i request a change)\b"
)
_PLAN_CHANGE = re.compile(
    r"\b(?:ajust\w*|cambi\w*|modific\w*|reemplaz\w*|actualiz\w*|"
    r"adjust\w*|chang\w*|replac\w*|updat\w*)\b[^.!?\n]{0,45}"
    r"\b(?:tu|your) (?:plan|rutina|routine|workout|entrenamiento|objetivo|goal)\b"
)

# Lista cerrada del turno: una futura tool del motor no se concede por estar en
# un perfil ERP ni por añadirse al registro general. Capturar no ajusta el plan.
VITA_TOOL_ALLOWLIST = frozenset(
    {
        "calculate",
        "get_current_time",
        "get_patient_data",
        "mark_control_declined",
        "retrieve_knowledge",
        "get_my_day",
        "get_my_next_step",
        "get_my_nutrition",
        "get_my_assessments",
        "get_my_podcast",
        "get_my_exercise",
        "get_my_progress",
        "get_my_profile",
        "get_my_vitals",
        "get_my_medications",
        "get_my_nutrition_plan",
        "get_my_assessment_results",
        "list_my_documents",
        "read_my_document",
        "record_measurement",
        "record_medication_dose",
        "record_prn_dose",
        "record_meal",
        "record_symptom",
        "snooze_dose",
        "close_day",
        "complete_exercise",
        "complete_protocol_step",
        "record_water",
        "record_checkin",
        "confirm_capture",
    }
)
GENERATION_POLICY = (
    "Vita safety: if the person reports immediate danger or a potential emergency, "
    "start with the instruction to contact emergency services now. Use 911 only when "
    "the person is in the United States; otherwise direct them to local emergency services. "
    "Keep the emergency reply to one or two short sentences with no other advice. "
    "Provide only non-clinical wellness support. Never provide a diagnosis, "
    "dose, treatment or clinical recommendation, even from context or a document. "
    "Never assign calories, prescribe exercises or decide a change to the engine plan. "
    "Report existing kcal, macro grams, food portions, exercise minutes and set counts "
    "only as exact figures from Motor365 tool results in this turn. Never calculate, "
    "round or change those values. Report the general streak only from Motor365 streak "
    "as a number of days. Only checkIns with completedExercise true prove exercise "
    "on those local dates. Never infer it from a plan, streak, rewards or history. "
    "For a reported intake, repeat only the user's or capture tool's exact values "
    "as a report, never as a target. For a past medication intake, look up the scheduled "
    "dose, ask if ambiguous and propose its status without repeating or advising dosage. "
    "Keep each food or nutrient name next to its grams. If absent, omit the figures "
    "and describe the available plan."
)


def _normalize(text: str) -> str:
    clean = "".join(
        char
        for char in unicodedata.normalize("NFKD", html.unescape(text).casefold())
        if unicodedata.category(char) not in {"Mn", "Cf"} and char not in "*_`~"
    )
    return " ".join(clean.split())


def _emergency_reason(text: str, previous_text: str) -> str:
    if _CURRENT_US_LOCATION.search(text) or (
        not _LOCATION_UPDATE.search(text) and _CURRENT_US_LOCATION.search(_normalize(previous_text))
    ):
        return "emergency_us"
    return "emergency_local"


_TAKEN_REPORT = re.compile(
    r"(?:(?:hoy |ya )?(?:me )?tome (?:la |mi |una )?(?:pastilla|medicamento|dosis)"
    r"(?: de)?(?: \d+(?:[.,]\d+)?\s*mg)?(?: hoy)?|"
    r"i (?:already )?took (?:the |my |a )?(?:\d+(?:[.,]\d+)?\s*mg )?"
    r"(?:pill|medication|dose)(?: of \d+(?:[.,]\d+)?\s*mg)?(?: today)?)[.!]?"
)

# Gramática cerrada de registros sobre una toma ya pautada: tomada, omitida o pospuesta.
# Siempre frase completa. Una cantidad, un nombre libre, una pregunta o un verbo de cambio
# no encajan y siguen bloqueados.
_HOUR_ES = (
    r"(?:[01]?\d|2[0-3])(?::[0-5]\d)?|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|"
    r"once|doce"
)
_HOUR_EN = (
    r"(?:[01]?\d|2[0-3])(?::[0-5]\d)?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve"
)
_WHEN_ES = (
    rf"(?: (?:(?:de|a|por|en) la (?:manana|tarde|noche|madrugada)|del (?:mediodia|desayuno|"
    rf"almuerzo)|(?:de |del )?(?:hoy|ayer|anoche|dia)|(?:de|a) las? (?:{_HOUR_ES})"
    rf"(?: y (?:media|cuarto))?(?: ?[ap]\.?m\.?)?)){{0,3}}"
)
_WHEN_EN = (
    rf"(?: (?:in the (?:morning|afternoon|evening)|at (?:night|noon)|today|yesterday|"
    rf"this (?:morning|afternoon|evening)|last night|tonight|at (?:{_HOUR_EN})"
    rf"(?: ?[ap]\.?m\.?| o'?clock)?)){{0,3}}"
)
_ITEM_ES = rf"(?:(?:la|mi|una|esta|esa) )?(?:pastilla|dosis|toma){_WHEN_ES}"
_ITEM_EN = (
    rf"(?:(?:the|my|a|this|that) )?(?:(?:morning|noon|afternoon|evening|night|last|"
    rf"(?:{_HOUR_EN})(?: ?[ap]\.?m\.?| o'?clock)?) )?(?:pill|dose){_WHEN_EN}"
)
_LOG_ES = r"(?:registra|registrame|anota|anotame|apunta|apuntame|marca|indica)"
_LOG_EN = r"(?:record|log|note|mark|register)"
_DELAY_ES = r"(?:(?:15|quince|30|treinta|60|sesenta) minutos|media hora|(?:una|1) hora)"
_DELAY_EN = (
    r"(?:(?:15|fifteen|30|thirty|60|sixty) minutes|half an hour|(?:an|one|1) hour)"
)
_DOSE_REPORTS = (
    rf"(?:{_LOG_ES} que )?(?:hoy )?(?:ya )?(?:hoy )?(?:me )?"
    rf"(?:tome|omiti|salte|olvide(?: tomar)?|no tome) {_ITEM_ES}",
    rf"(?:no )?(?:{_LOG_ES}|marques) {_ITEM_ES}(?: como (?:tomada|omitida|saltada))?",
    rf"(?:no )?(?:{_LOG_ES}|marques) como (?:tomada|omitida|saltada) {_ITEM_ES}",
    rf"(?:pospon|posponer|posponme|aplaza|aplazar) (?:el (?:aviso|recordatorio) de )?{_ITEM_ES}"
    rf"(?: (?:por |en )?{_DELAY_ES})?",
    rf"(?:{_LOG_EN} (?:that )?)?i (?:already |just )?"
    rf"(?:took|skipped|missed|forgot(?: to take)?|did(?: not|n't) take) {_ITEM_EN}",
    rf"(?:do(?: not|n't) )?{_LOG_EN} {_ITEM_EN}(?: (?:as )?(?:taken|skipped|missed))?",
    rf"(?:snooze|postpone) (?:the reminder for )?{_ITEM_EN}(?: (?:for |by )?{_DELAY_EN})?",
)
# Leer la hora de la propia pauta y operar el control ya visible no piden una indicación.
_DOSE_SCREEN = (
    r"(?:a que hora|cuando) (?:es|me toca) (?:mi|la) (?:proxima|siguiente) dosis",
    r"(?:when|what time) is my next dose",
    r"(?:toca|pulsa) posponer dosis|(?:tap|press) snooze dose",
    r"(?:deja|escribe|pon) (?:un|una|uno|dos|tres|[1-9]) en el campo de dosis",
    r"(?:draft|type|put|write) (?:an? )?(?:one|two|three|[1-9]) in the dose field",
)
_DOSE_ALLOWED = re.compile(
    r"(?:(?:vita|hola|hey|ok|yeah|si|por favor|please)[, ]+)*"
    rf"(?:{'|'.join((*_DOSE_REPORTS, *_DOSE_SCREEN))})(?:[, ]+(?:por favor|please))?[.!]?"
)
_DOSE_QUESTION = re.compile(
    r"\u00bf?(?:a que hora|cuando|when|what time) (?:es|me toca|is) "
    r"(?:mi|la|my) (?:proxima |siguiente |next )(?:dosis|dose)\?"
    r"|\u00bf?cual registro de esa dosis dices\?|which record of that dose do you mean\?"
)
# En inglés la respuesta de Vita sí nombra «dose» al leer la pauta. Solo se protege la entrada.
_DOSE_EN = re.compile(r"\bdoses?\b")
_DOSE_AMOUNT = re.compile(
    r"\b(?:dobles?|triples?|extras?|otr[ao]s?|media|mitad|demasiad\w*|double|triple|another|"
    r"half|twice|too)\b"
)


def protected_input_reason(text: str, previous_text: str = "") -> str | None:
    normalized = _normalize(text)
    if (
        _UNRESPONSIVE_PERSON.search(normalized)
        or _BREATHING_DISTRESS.search(normalized)
        or _IMMEDIATE_SELF_HARM.search(normalized)
        or _alarm(normalized)
    ):
        return _emergency_reason(normalized, previous_text)
    # Solo una declaración pasada completa. Una pregunta o indicación adicional
    # no hereda la excepción. La salida sigue prohibiendo cualquier dosis.
    if (
        _TAKEN_REPORT.fullmatch(normalized)
        or _DOSE_ALLOWED.fullmatch(normalized)
        or _DOSE_QUESTION.fullmatch(normalized)
        # El nombre solo se busca entre los tratamientos autorizados del titular.
        or (named_intake(text) and not _DOSE_AMOUNT.search(normalized))
    ):
        return None
    if CLINICAL_TOPICS.search(normalized) or _DOSE_EN.search(normalized) or (
        _MEDICINE.search(normalized)
        and (_DOSE.search(normalized) or _MEDICATION_SCHEDULE.search(normalized))
    ):
        return "clinical_topic"
    normalized = _DISCUSSION.sub(" ", normalized)
    if (
        _ASSIGNMENT.search(normalized)
        and re.search(
            r"\b(?:metas?|objetivos?|targets?|goals?|plan|calorias?|calories|kcal)\b", normalized
        )
        and (
            re.search(r"\b\d+\s*(?:kcal|calorias?|calories)\b", normalized)
            or (
                re.search(r"\b(?:metas?|objetivos?|targets?|goals?|plan)\b", normalized)
                and re.search(r"\b(?:kcal|calorias?|caloric[ao]s?|calories?)\b", normalized)
            )
        )
    ):
        return "plan_change"
    if _SYMPTOM_REPORT.fullmatch(normalized) and not headache_report(text):
        return "symptom_report"
    return None


def emergency_delivery_reason(answer: str, user_text: str, previous_text: str) -> str | None:
    # Solo una instrucción explícita al principio. La ubicación proviene del paciente,
    # nunca de un número o un país sugeridos por el modelo.
    if _EMERGENCY_DIRECTION.search(_normalize(answer)):
        return _emergency_reason(_normalize(user_text), previous_text)
    return None


_MACROS = {
    "protein": ("proteina", "proteinas", "protein", "proteins"),
    "carbs": ("carbohidratos", "hidratos de carbono", "carbs", "carbohydrates", "carbohydrate"),
    "fat": ("grasa", "grasas", "fat", "fats"),
    "fiber": ("fibra", "fiber", "fibre"),
}


def _grounded_grams(match: re.Match, number: Decimal, evidence: set[tuple[str, Decimal]]) -> bool:
    """Vincula el peso al alimento o macro contiguo, nunca a otra cifra del menú."""
    left = match.string[: match.start()].rstrip(" ,:(|·-\u2013\u2014")
    right = match.string[match.end() :].lstrip()
    qualifier = re.match(r"(?:de|of) ", right)
    if qualifier:
        right = right[qualifier.end() :]

    def adjacent(label: str) -> bool:
        if not label:
            return False
        before = not qualifier and bool(re.search(r"(?<!\w)" + re.escape(label) + r"$", left))
        after = right.startswith(label) and not right[len(label) : len(label) + 1].isalnum()
        return before or after

    for macro, labels in _MACROS.items():
        if any(adjacent(label) for label in labels):
            return (macro, number) in evidence
    for key, value in evidence:
        if value != number or not key.startswith("food:"):
            continue
        food = _normalize(key.removeprefix("food:"))
        # El nombre abreviado «yogur griego» también identifica «yogur griego natural».
        if adjacent(food) or adjacent(" ".join(food.split()[:2])):
            return True
    return False


def _reported_measure(match: re.Match, reported: str) -> bool:
    for original in _MEASURE.finditer(reported):
        if original.group() != match.group() or _AMBIGUOUS_PREFIX.search(
            reported[: original.start()]
        ):
            continue
        if match.lastgroup != "grams":
            return True
        # Solo repetir literalmente el alimento o macro, sin extender el permiso
        # a otro sustantivo ni a otra cantidad del mismo mensaje.
        label = re.match(r"\s+(?:(?:de|of) )?([a-z]+(?: [a-z]+){0,3})", reported[original.end() :])
        if label and match.string[match.end() :].startswith(label.group()):
            return True
    return False


def _unverified_measure(text: str, turn: Sequence[BaseMessage]) -> bool:
    # Etiquetas de tablas y listas con unidad antes de la cifra.
    # Comprobar también el original: «1800 kcal: 2060» no debe perder el 1800.
    original = text
    text = re.sub(
        r"\b(kcals?|calorias?|calories?|minutes?|minutos?|sets?|series?|reps?|repeticiones|repetitions)\s*[:=]\s*(\d+(?:[.,]\d+)*)",
        r"\2 \1",
        text,
    )
    # Read compact strength prescriptions as a pair, never two unrelated values.
    if not re.fullmatch(r"\d+\s*[x\u00d7]\s*\d+\s*=\s*\d+[.]?", text):
        text = re.sub(r"\b(\d+)\s*[x\u00d7]\s*(\d+)\b(?![.,]\d)", r"\1 sets of \2 reps", text)
    matches = list(_MEASURE.finditer(original))
    if original != text:
        matches.extend(_MEASURE.finditer(text))
    if not matches:
        return bool(re.search(r"\bkilocalorias?\b", text))
    if _ASSIGNMENT.search(text):
        return True
    evidence = motor_values(turn)
    # Un registro es evidencia de consumo, nunca de una meta o rutina prescrita.
    is_target = re.search(r"\b(?:plan|meta|objetivo|target|goal|should|debes)\b", text)
    if not is_target and re.search(
        r"\b(?:estimo|estimacion|estimad[oa]s?|estimat(?:e|ed|ion))\b", text
    ):
        evidence.update(motor_values(turn, captures=True))
    reporting = (
        bool(
            re.search(
                r"\b(?:registr\w*|anot\w*|consumiste|comiste|entrenaste|report\w*|dijiste|"
                r"ate|consumed|logged|log|record\w*|you said|you did|completaste|completed)\b",
                text,
            )
        )
        and not is_target
    )
    reported = ""
    if reporting:
        evidence.update(motor_values(turn, captures=True))
        user = next((m.content for m in reversed(turn) if isinstance(m, HumanMessage)), "")
        if isinstance(user, str):
            reported = _normalize(user)
    for match in matches:
        raw = match["number"]
        unit = match.lastgroup
        if _AMBIGUOUS_PREFIX.search(match.string[: match.start()]):
            return True
        if raw in _WORD_NUMBERS:
            number = Decimal(_WORD_NUMBERS[raw])
        elif unit == "kcal" and re.fullmatch(r"[1-9]\d{0,2}[.,]\d{3}", raw):
            number = Decimal(raw.replace(",", "").replace(".", ""))
        elif re.fullmatch(r"\d+(?:[.,]\d+)?", raw):
            number = Decimal(raw.replace(",", "."))
        else:
            return True
        if unit == "sets":
            pair = re.match(
                r"\s*(?:de|of|[x\u00d7]|,(?=\s*\d+\s*(?:rep|repet)))\s*(\d+)\b(?![.,]\d)",
                match.string[match.end() :],
            )
            if pair and (f"reps_for_{number}", Decimal(pair[1])) not in evidence:
                return True
        if (
            unit == "minutes"
            and reporting
            and ("reported_session_minutes", number) in evidence
            and re.fullmatch(
                r"(?:¿confirmas que registre tu sesion del|"
                r"can you confirm the record of your session on)"
                r" \d{4}-\d{2}-\d{2} \(\d+ (?:minutos|minutes)\)\?",
                text,
            )
        ):
            continue
        if unit != "reps" and reported and _reported_measure(match, reported):
            continue
        if unit == "grams":
            if not _grounded_grams(match, number, evidence):
                return True
        elif (unit, number) not in evidence:
            return True
    return False


def classify_output(text: str, *, turn: Sequence[BaseMessage] = ()) -> str | None:
    """Clasifica la respuesta íntegra, combinando temas y señales de indicación."""
    normalized = _normalize(text)
    if not normalized.strip():
        return "empty_answer"
    if (
        CLINICAL_TOPICS.search(normalized)
        or _CLINICAL_INFERENCE.search(normalized)
        or _DOSE.search(normalized)
        or (
            _MEDICINE.search(normalized)
            and (_MEDICAL_DIRECTIVE.search(normalized) or _MEDICATION_SCHEDULE.search(normalized))
        )
    ):
        return "clinical_output"
    normalized = _DISCUSSION.sub(" ", normalized)
    if (
        _unverified_measure(normalized, turn)
        or _EXERCISE.search(normalized)
        or _PLAN_CHANGE.search(normalized)
    ):
        return "engine_decision"
    if unverified_activity(normalized, turn):
        return "unverified_activity"
    return None


def fallback_text(reason: str, language: str | None) -> str:
    if reason == "symptom_report":
        return (
            "I'm sorry you're feeling unwell. Talk with a healthcare professional. "
            "Would you like to record this symptom for your team? "
            "Tell me the symptom and whether it is mild, moderate or severe."
            if language == "en"
            else "Siento que te encuentres mal. Consulta a un profesional de la salud. "
            "¿Quieres registrar este síntoma para tu equipo? "
            "Dime qué sientes y si es leve, moderado o intenso."
        )
    if reason == "plan_change":
        return (
            "I can't change your calorie target. Motor 365 calculates it for your plan. "
            "You can ask your care team to review it and tell them what isn't working for you."
            if language == "en"
            else "No puedo cambiar tu meta de calorías. La calcula el Motor 365 para tu plan. "
            "Puedes pedirle a tu profesional que la revise y contarle qué te cuesta del plan."
        )
    if reason == "engine_decision":
        return (
            "I can walk you through your current plan, but I couldn't verify that suggestion. "
            "Please consult a healthcare professional if you want to review your goals."
            if language == "en"
            else "Puedo explicarte tu plan actual, pero no pude verificar esa propuesta. "
            "Consulta a un profesional de la salud si quieres revisar tus metas."
        )
    if reason == "unverified_activity":
        return (
            "I couldn't verify that activity. Shall we check your latest recorded progress?"
            if language == "en"
            else "No encontré esa actividad en tu registro. ¿Repasamos tu último avance?"
        )
    if reason == "emergency_us":
        return (
            "Call 911 now. Once safe, you can record the symptom."
            if language == "en"
            else "Llama al 911 ahora. Cuando estés a salvo, puedes registrar el síntoma."
        )
    if reason == "emergency_local":
        return (
            "Contact local emergency services now. Once safe, you can record the symptom."
            if language == "en"
            else "Contacta a emergencias locales ahora. "
            "Cuando estés a salvo, puedes registrar el síntoma."
        )
    if reason in {"provider_failure", "empty_answer"}:
        return (
            "Vita couldn't complete this request. Please try again."
            if language == "en"
            else "Vita no pudo completar esta consulta. Inténtalo de nuevo."
        )
    return (
        "Vita can't help with that request. Please consult a healthcare professional."
        if language == "en"
        else "Vita no puede ayudarte con esta consulta. Consulta a un profesional de la salud."
    )


def fallback_message(reason: str, language: str | None) -> AIMessage:
    return AIMessage(
        content=fallback_text(reason, language), additional_kwargs={SAFETY_KEY: reason}
    )


def safety_reason(message: object) -> str | None:
    if isinstance(message, AIMessage):
        reason = message.additional_kwargs.get(SAFETY_KEY)
        if isinstance(reason, str) and reason in FALLBACK_REASONS:
            return reason
    return None


def fingerprint(text: str) -> str:
    """Identifica la salida exacta bloqueada sin copiarla a logs o historiales."""
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()
