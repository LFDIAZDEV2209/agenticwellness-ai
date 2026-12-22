"""Selección acotada al catálogo autorizado del turno. Metadata no concede tools."""

import re
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFD", value.casefold())
    return "".join(c for c in value if unicodedata.category(c) != "Mn")


class RoutingMetadata(BaseModel):
    topics: list[str] = Field(default_factory=list, max_length=32)
    keywords: list[str] = Field(default_factory=list, max_length=32)
    channels: list[Literal["text", "voice"]] = Field(default_factory=list)


class AuthorizedAgent(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel)
    id: str = Field(min_length=1)
    runtime_key: str = Field(min_length=1)
    slug: str | None = None
    name: str
    description: str | None = None
    specialty: str | None = None
    version_id: str = Field(min_length=1)
    version_number: int = Field(ge=1)
    routing: RoutingMetadata


@dataclass(frozen=True)
class RouteDecision:
    agent: AuthorizedAgent | None
    reason: str


Classifier = Callable[[str, list[AuthorizedAgent]], Awaitable[str | None]]

# Traducciones de etiquetas del catálogo, nunca IDs ni una lista de agentes fija.
# Especialistas nuevos siguen usando sus nombres/metadata y el clasificador acotado.
_LABEL_TRANSLATIONS = (
    {"psychology", "psicologia", "mental health", "salud mental"},
    {"nutrition", "nutricion"},
    {"medical", "medicine", "medicina"},
)


def _positive_text(value: str) -> str:
    # Evita que «no quiero nutrición, quiero ...» active el dominio negado.
    return re.sub(
        r"\b(?:no|not|don't|do not)\s+(?:(?:quiero|want|necesito|need)\s+)?[^,;.!?]+",
        "",
        normalize(value),
    )


def _availability_query(text: str) -> bool:
    # Estado de la conversación, no documentación clínica ni datos del plan.
    return bool(
        re.fullmatch(
            r"(?:vita[ ,¿]*)?(?:y |and )?(?:"
            r"por que (?:(?:ahora (?:si )?|antes no |no ))?(?:funcionas?|respondes|respondias)|"
            r"(?:ya |ahora )?(?:estas (?:funcionando|disponible|lista)|funcionas|respondes)|"
            r"why (?:are you|is the (?:chat|voice call|app)) (?:working|responding)(?: now)?|"
            r"are you (?:working|responding|available|ready)(?: now)?)",
            text.strip("¿?! .,;"),
        )
    )


APPLICATION_NAME = "Vita by Antares"
_COPP_NAME = r"copp[-\s\u2010-\u2015]*add?res+d"
# Preguntas del paciente: "Antares" es parte de la marca, pero sigue siendo una forma
# razonable de preguntar por el nombre de la app.
_LEGACY_APPLICATION_NAME = rf"(?:{_COPP_NAME}|antares)"
# Corrección de la respuesta hablada: solo el nombre anterior (Copp Adresd, con o sin
# "/Antares" detrás). "Antares" suelto ya forma parte de la marca vigente y no se reemplaza.
# Los límites distinguen la marca de dominios, direcciones y nombres técnicos.
LEGACY_APPLICATION_NAME = re.compile(
    rf"(?<![\w@./-])(?:{_COPP_NAME}(?:\s*/\s*{_LEGACY_APPLICATION_NAME})*"
    rf"|antares(?:\s*/\s*antares)*\s*/\s*{_COPP_NAME}(?:\s*/\s*{_LEGACY_APPLICATION_NAME})*)"
    rf"(?![\w@/-]|\.\w)",
    re.IGNORECASE,
)
# Pregunta que es solo un nombre ("Antares?", "Copp Adresd/Antares"): se responde con la marca.
_BARE_NAME_QUESTION = re.compile(
    rf"(?<![\w@./-]){_LEGACY_APPLICATION_NAME}"
    rf"(?:\s*/\s*{_LEGACY_APPLICATION_NAME})*(?![\w@/-]|\.\w)",
    re.IGNORECASE,
)


def application_name_statement(language: str | None) -> str:
    if language == "en":
        return f"The app is called {APPLICATION_NAME}."
    return f"La aplicación se llama {APPLICATION_NAME}."


def application_name_reply(text: str, language: str | None = None) -> str | None:
    """Resuelve preguntas directas sobre el nombre del producto, en ES y EN."""
    question = re.sub(r"\s+", " ", normalize(text)).strip("¿?¡! .,;").replace("\u2019", "'")
    question = re.sub(r"^vita[ ,¿]+", "", question)
    if _BARE_NAME_QUESTION.fullmatch(question):
        return application_name_statement(language)
    if re.fullmatch(
        r"(?:como se llama (?:la|esta|tu) (?:app|aplicacion)|"
        r"cual es el nombre de (?:la|esta|tu) (?:app|aplicacion)|"
        r"(?:(?:la|esta) (?:app|aplicacion)|esto) (?:se llama|sigue siendo|es) "
        rf"{_LEGACY_APPLICATION_NAME}|"
        rf"estoy (?:en|usando) (?:la (?:app|aplicacion) de )?{_LEGACY_APPLICATION_NAME})"
        r"(?:[, ]+por favor)?",
        question,
    ):
        return application_name_statement("es")
    if re.fullmatch(
        r"(?:what(?: is|'s) (?:the name of (?:the|this|your) (?:app|application)|"
        r"(?:the|this|your) (?:app|application) called)|"
        r"is (?:this(?: (?:app|application))?|the (?:app|application)) (?:still )?(?:called )?"
        rf"{_LEGACY_APPLICATION_NAME}|"
        rf"am i (?:using|on) (?:the (?:app|application) from )?{_LEGACY_APPLICATION_NAME})"
        r"(?:[, ]+please)?",
        question,
    ):
        return application_name_statement("en")
    return None


def _service_query(text: str) -> bool:
    if application_name_reply(text) is not None:
        return True
    text = text.strip("¿?! .,;")
    arithmetic = re.sub(r"^(?:cuanto es|calcula|calculate|what is|how much is)\s+", "", text)
    arithmetic = re.sub(r"\s+(?:please|por favor)$", "", arithmetic)
    arithmetic = re.sub(
        r"\b(?:por|mas|menos|dividido entre|plus|minus|times|divided by)\b", "+", arithmetic
    )
    if re.search(r"\d", arithmetic) and re.fullmatch(r"[\d\s.,()+*/%=^\-]+", arithmetic):
        return True
    if re.fullmatch(
        r"(?:hola|hello|hi|hey|buenos dias|buenas tardes|good morning|good evening)"
        r"(?: vita)?[ ,.!]*(?:(?:como estas|how are you)(?: doing)?(?: hoy| today)?)?",
        text,
    ):
        return True
    if re.search(r"\b(quien eres|who are you|tu nombre|your name)\b", text):
        return True
    if _availability_query(text):
        return True
    # Solo ayuda genérica completa: un tema añadido debe conservar su lectura/RAG.
    if re.fullmatch(
        r"(?:vita[ ,¿]*)?(?:que puedes hacer(?: por mi)?|en que puedes ayudarme|"
        r"como (?:me puedes ayudar|puedes ayudarme)|what can you do(?: for me)?|"
        r"what can you help me with|how can you help me)(?: hoy| today)?",
        text,
    ):
        return True
    if re.match(r"^(?:gracias|thank you|thanks)\b", text) and not re.search(
        r"\b(pero|but|ahora|now|also)\b", text
    ):
        return True
    return bool(
        re.search(r"\b(app|aplicacion|application)\b", text)
        and re.search(
            r"\b(ayuda|usar|uso|utilizar|abro|abrir|help|use|using|open|settings)\b", text
        )
    )


async def select_agent(
    text: str,
    catalog: list[AuthorizedAgent],
    *,
    channel: str = "text",
    explicit: str | None = None,
    previous: str | None = None,
    classifier: Classifier | None = None,
) -> RouteDecision:
    # El catálogo del backend solo distingue texto y voz. WhatsApp es un canal
    # textual: hereda la elegibilidad de texto para mantener paridad con la app.
    eligibility = "text" if channel == "whatsapp" else channel
    allowed = [agent for agent in catalog if eligibility in agent.routing.channels]
    if explicit and explicit != "base":
        matches = [a for a in allowed if explicit in {a.id, a.runtime_key, a.slug}]
        if not matches:
            raise ValueError("agent_not_authorized")
        return RouteDecision(matches[0], "explicit")
    # «No respondes» describe el servicio; no es la negación de un dominio.
    if _availability_query(normalize(text)):
        return RouteDecision(None, "service_fast_path")
    normalized = _positive_text(text)
    # Saludos/identidad no consultan un segundo modelo ni heredan especialista.
    if re.fullmatch(r"[\W]*(?:hola|hello|hi|hey|quien eres|who are you)[\W]*", normalized):
        return RouteDecision(None, "general")
    if _service_query(normalized):
        return RouteDecision(None, "service_fast_path")
    scored: list[tuple[int, AuthorizedAgent]] = []
    for agent in allowed:
        terms = [
            agent.name,
            agent.specialty or "",
            agent.slug or "",
            *agent.routing.topics,
            *agent.routing.keywords,
        ]
        labels = set(map(normalize, [agent.specialty or "", agent.slug or "", agent.name]))
        for translations in _LABEL_TRANSLATIONS:
            if labels & translations:
                terms.extend(translations)
        score = sum(
            1 + min(len(term.split()) - 1, 2)
            for term in set(map(normalize, terms))
            if term and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", normalized)
        )
        if score:
            scored.append((score, agent))
    scored.sort(key=lambda item: (-item[0], item[1].id))
    if scored and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return RouteDecision(scored[0][1], "catalog_rule")
    if (
        not scored
        and previous
        and re.match(
            r"^(?:y eso|y como|y que|y entonces|and (?:that|how|what)|how (?:do|can) i|eso)\b",
            normalized.strip("¿?! ."),
        )
    ):
        active = next((a for a in allowed if a.id == previous), None)
        if active:
            return RouteDecision(active, "continuity")
    nonliteral = (
        not scored
        and len(normalized.split()) >= 3
        and bool(
            re.search(
                r"[¿?]|\b(me|mi|mis|tengo|siento|estoy|necesito|quiero|busco|quisiera|puedo|"
                r"que|como|sobre|explica|explicame|orienta|my|i|feel|feeling|need|want|looking|"
                r"about|explain|tell|what|how|why)\b",
                normalized,
            )
        )
    )
    if classifier and allowed and (len(scored) > 1 or nonliteral):
        candidates = [a for _, a in scored] if scored else allowed
        selected = await classifier(text, candidates)
        active = next((a for a in candidates if a.id == selected), None)
        if active:
            return RouteDecision(active, "structured_classifier")
    return RouteDecision(None, "general" if not scored else "clarification")


def documentation_query(text: str) -> bool:
    """Intención documental ES/EN; no confunde un test personal con su protocolo."""
    return bool(
        re.search(
            r"\b(documentacion|documentos?|documentation|documents?|manual|manuales|"
            r"protocolo|protocolos|protocols?|guia|guias|guidelines?|fuentes?|sources?|"
            r"bibliografia|bibliography|rag|material (?:cargado|adjunto)|uploaded|attached)\b",
            _positive_text(text),
        )
    )


def service_query(text: str) -> bool:
    """Servicio/saludo sin lectura de ficha ni recuperación documental."""
    return _service_query(normalize(text))


def patient_document_query(text: str) -> bool:
    """Busca contenido del expediente; el listado y la apertura siguen por ID."""
    normalized = _positive_text(text)
    return bool(
        re.search(
            r"\b((mi|mis|my) (documentos?|archivos?|expediente|examen|informe|"
            r"(?:uploaded )?(?:documents?|files?|report|exam|chart))|"
            r"(documento|archivo|examen|informe) que (subi|cargue)|"
            r"(document|file|report|exam) i uploaded)\b",
            normalized,
        )
        and re.search(
            r"\b(segun|dice|dicen|contenido|resume|resumen|menciona|say|says|according|"
            r"contents?|summari[sz]e|mention)\b",
            normalized,
        )
    )


def patient_record_query(text: str) -> bool:
    """Abre el catálogo de lecturas si se pide un dato personal de la ficha."""
    text = _positive_text(text)
    return bool(
        re.search(
            r"\b(perfil|ficha|profile|record|mis datos|my data|edad|age|metas?|goals?|"
            r"alergias?|allergies|restricciones|restrictions|peso|talla|imc|weight|height|bmi|"
            r"antropometria|anthropometry|"
            r"signos vitales|vitals?|biometria|biometrics|presion|tension arterial|blood pressure|"
            r"pulso|heart rate|glucosa|glucose|blood sugar|saturacion|oxygen|temperatura|"
            r"temperature|grasa corporal|body fat|sueno|sleep|medicamentos?|medicacion|"
            r"meds|medications?|tratamientos?|treatments?|dosis|doses?|suplementos?|supplements?|"
            r"expediente|documentos?|documents?|archivos?|files?|baterias?|batteries|"
            r"resultados?|scores?|ciclo nutricional|nutrition cycle|recomendaciones|"
            r"recommendations|historial de comidas|meal history|plan completo|full meal plan|"
            r"plan de 30 dias|30.day plan)\b",
            text,
        )
        and re.search(
            r"\b(mi|mis|yo|me|my|i|mine|ayer|yesterday|hoy|today|tomo|tome|tomado|"
            r"muestrame|show|dime|tell me|registrad[oa]s?|recorded)\b",
            text,
        )
    )


_RECORD_TOPIC_PATTERNS = {
    "vitals": (
        r"signos vitales|vitals?|biometria|biometrics|presion|tension arterial|blood pressure|"
        r"pulso|frecuencia cardiaca|heart rate|glucosa|glucose|blood sugar|saturacion|oxygen|"
        r"temperatura|temperature|grasa corporal|body fat|sueno|sleep|reloj|manilla|anillo|"
        r"wearable|watch|tracker|spo2|pasos|steps|calorias activas|active calories|"
        r"distancia|distance"
    ),
    "profile": (
        r"perfil|ficha|profile|edad|age|metas?|goals?|alergias?|allergies|restricciones|"
        r"restrictions|peso|talla|imc|weight|height|bmi|antropometria|anthropometry"
    ),
    "medications": (
        r"medicamentos?|medicacion|meds|medications?|tratamientos?|treatments?|"
        r"dosis|doses?|suplementos?|supplements?"
    ),
    "assessments": (
        r"evaluaciones?|assessments?|tests?|baterias?|batter(?:y|ies)|puntajes?|scores?|"
        r"resultados? (?:de (?:mis )?)?(?:pruebas|evaluaciones|tests)"
    ),
    "nutrition_plan": (
        r"ciclo nutricional|nutrition cycle|historial de comidas|meal history|"
        r"plan completo|full meal plan|plan de 30 dias|30.day plan"
    ),
    "documents": r"expediente|documentos?|documents?|archivos?|files?|informes?|reports?",
}


def voice_record_topics(text: str) -> set[str]:
    normalized = _positive_text(text)
    return {
        topic
        for topic, pattern in _RECORD_TOPIC_PATTERNS.items()
        if re.search(rf"\b(?:{pattern})\b", normalized)
    }


def voice_record_lookup(text: str) -> bool:
    return patient_record_query(text) or bool(
        re.search(
            r"\b(?:mi|mis|my|mine|muestrame|dime|show me|tell me)\b|"
            r"^(?:los|las) (?:del|de la) (?:reloj|manilla|anillo|wearable)\b|"
            r"^(?:the ones from|from) (?:the|my) (?:watch|wearable|tracker)\b",
            _positive_text(text).strip("¿?! ."),
        )
    )


def voice_document_list_lookup(text: str) -> bool:
    # Mencionar el nombre del recurso al pedir el listado personal no basta
    # para activar RAG. Una referencia a una guía o un protocolo sí lo hace.
    without_resource = re.sub(r"\b(?:documentos?|documents?)\b", "", _positive_text(text))
    return voice_record_lookup(text) and not documentation_query(without_resource)


def voice_record_followup(text: str) -> bool:
    """Reconoce referencias elípticas, sin heredar el tema de cualquier pregunta."""
    normalized = _positive_text(text).strip("¿?¡! .,;:")
    return bool(
        re.fullmatch(
            r"(?:(?:y|entonces|and|so|what about|how about|muestrame|dime|show me|tell me) )?"
            r"(?:(?:los|las|the) (?:de |del |from )?)?"
            r"(?:de )?(?:ayer|hoy|anoche|esta semana|la semana pasada|ultim[oa]s? "
            r"(?:(?:\d+|siete|tres) )?dias?|yesterday|today|last night|this week|last week|"
            r"(?:last|past) (?:(?:\d+|few|seven|three) )?days?|"
            r"cuales(?: son| eran)?|cuantos|el resto|lo demas|which ones?|the rest|what else)"
            r"(?: por favor| please)?",
            normalized,
        )
        or re.match(
            r"^(?:como asi (?:el )?\d|de que (?:fecha|dia) hablas|"
            r"what do you mean (?:by |on )?(?:the )?(?:\d|january|february|march|april|may|"
            r"june|july|august|september|october|november|december)\b)",
            normalized,
        )
    )


def headache_intake(text: str) -> str | None:
    """A completed, single intake with an explicit headache reason. Never infer a dose."""
    match = re.fullmatch(
        r"(?:(?:ya )?(?:me )?tom[ée] (?:un |una )?([^\W\d_]{3,50})"
        r" (?:porque (?:me dol[íi]a la cabeza|ten[íi]a dolor de cabeza)|"
        r"por (?:el )?dolor de cabeza)"
        r"|i (?:just )?took (?:an? )?([^\W\d_]{3,50})"
        r" (?:because (?:my head hurt|i had a headache)|for (?:a |my )?headache))[.!]?",
        unicodedata.normalize("NFC", text.strip()),
        re.I,
    )
    if not match:
        return None
    name = match[1] or match[2]
    if normalize(name) in {
        "agua",
        "water",
        "pastilla",
        "pill",
        "medicamento",
        "medication",
        "algo",
        "something",
    }:
        return None
    return name


def reminder_minutes(text: str) -> int | None:
    """A relative request for the nearest reminder, never a medication or dose change."""
    match = re.fullmatch(
        r"(?:por favor[, ]+|please )?(?:"
        r"(?:recuerdame|avisame) (?:que tome |tomar |tomarme |de tomar )?"
        r"(?:mi |el |la )?(?:medicamento|medicina|medicacion|pastilla|toma|dosis) "
        r"(?:en |dentro de )|"
        r"remind me (?:to take |about )?(?:my |the )?(?:medication|medicine|pill|dose|meds) in )"
        r"(una hora|1 hora|an hour|one hour|1 hour|media hora|half an hour|"
        r"(?:15|30|60)\s*(?:minutos|minutes|min))"
        r"(?:,? por favor|,? please)?[.!]?",
        normalize(text.strip()),
    )
    if not match:
        return None
    delay = match[1]
    if delay.startswith("15"):
        return 15
    return 30 if delay.startswith(("30", "media", "half")) else 60


def capture_query(text: str) -> bool:
    """El paciente reporta un dato para registrarlo (medición, toma, comida o ánimo).

    Solo enruta al planificador con tools de propuesta; ningún registro ocurre sin la
    confirmación explícita del turno siguiente.
    """
    if headache_intake(text) or reminder_minutes(text):
        return True
    text = _positive_text(text)
    if re.search(r"\b(?:cierra|cerrar|cierre|close)\b.{0,20}\b(?:dia|day)\b", text):
        return True
    domain = (
        r"\b(peso|pese|weight|weigh|presion|tension|blood pressure|pulso|frecuencia cardiaca|"
        r"heart rate|saturacion|oxigeno|oxygen|temperatura|temperature|fiebre|fever|"
        r"prn|a demanda|as needed|"
        r"medicamentos?|medicinas?|pastillas?|dosis|toma|pill|pills|meds|medications?|doses?|"
        r"desayuno|almuerzo|merienda|cena|comida|breakfast|lunch|snack|dinner|meal|"
        r"ejercicio|rutina|entrenamiento|exercise|workout|protocolo|protocol|cofre|chest|vitals|"
        r"sintoma|symptom|dolor|pain|recordatorio|reminder|aviso|"
        r"agua|water|animo|estado de animo|mood|check.?in)\b"
    )
    if not re.search(domain, text):
        return False
    record_verb = re.search(
        r"\b(pospon|posponer|aplaza|aplazar|snooze|postpone|registres|registra|registrar|registrame|anota|anotar|apunta|apuntar|guarda|guardar|"
        r"agrega|agregar|anade|marca|marcar|record|log|save|add|track|mark)\b",
        text,
    )
    # «Ya me tomé la pastilla», «hoy pesé 80 kg», «mi presión es 120/80», «I took my meds».
    report = re.search(
        r"\b(ya (?:me )?tome|me tome|tome|olvide|se me olvido|desayune|almorce|cene|comi|"
        r"termine|complete|hice|finished|completed|did|bebi|drank|took|skipped|missed|forgot|had|ate)\b",
        text,
    ) or re.search(r"\d+(?:[.,]\d+)?\s*(?:/\s*\d+|kg|kilos?|bpm|lpm|%|°|grados|c\b)", text)
    question = re.search(r"^(?:que|cual|cuanto|cuando|como|what|which|how|when)\b", text)
    return bool(record_verb or (report and not question))


def plan_reason_topic(text: str) -> str | None:
    """Only a standalone request to explain the current plan, never a mutation."""
    question = normalize(text).strip("¿?¡! .")
    match = re.fullmatch(
        r"(?:(?:(?:explicame |me explicas )?por que (?:cambio |se ajusto |esta |hoy )?)"
        r"(?:mi |el |la |este |esta )?"
        r"|(?:explain )?why (?:did |is |has )?(?:my |today's |the )?)"
        r"(?P<item>plan nutricional|menu|cena|comida|dieta|meal plan|dinner|nutrition plan|"
        r"sesion|ejercicio|entrenamiento|rutina|workout|exercise|training|plan)"
        r"(?: de hoy| hoy| today)?"
        r"(?: (?:es |esta )?(?:mas suave|mas ligero|mas ligera|en pausa|diferente|"
        r"mas simple|cambio|change|changed|different|simpler|easier|lighter|on hold))?"
        r"(?: hoy| today)?",
        question,
    )
    if not match:
        return None
    item = match["item"]
    if item == "plan":
        return "day"
    if item in {
        "sesion",
        "ejercicio",
        "entrenamiento",
        "rutina",
        "workout",
        "exercise",
        "training",
    }:
        return "exercise"
    return "nutrition"


def water_target_query(text: str) -> bool:
    """Solo la meta diaria. El consumo, los registros y los síntomas siguen sus propias rutas."""
    return bool(
        re.fullmatch(
            r"(?:hola[ ,]+)?(?:vita[ ,¿]+)?(?:"
            r"cuanta agua (?:debo|tengo que|deberia|me toca) (?:tomar|beber)|"
            r"(?:cual es |dime )?mi (?:meta|objetivo)(?: diari[oa])? de (?:agua|hidratacion)|"
            r"cuanta agua (?:dice|indica|marca) mi plan|"
            r"how much water (?:should i|do i need to) drink|"
            r"(?:what(?: is|'s) )?my (?:daily )?(?:water|hydration) (?:goal|target)"
            r")(?: hoy| de hoy| para hoy| al dia| today| for today| per day)?",
            normalize(text).strip(" ¿?¡!.").replace("\u2019", "'"),
        )
    )


def headache_report(text: str) -> bool:
    # Solo el reporte simple, sin indicaciones, cambios de dosis ni señales adicionales.
    return bool(
        re.fullmatch(
            r"(?:(?:hola[ ,]+)?(?:vita[ ,]+)?(?:hoy )?(?:me duele la cabeza|tengo dolor de cabeza)"
            r"|i have a headache|my head hurts)[.!]?",
            normalize(text.strip()),
        )
    )


def capability_scope(text: str, *, unambiguous: bool = False) -> str | None:
    """Atajos a lecturas; los datos reales y sus permisos siempre vienen de BACK."""
    if plan_reason_topic(text):
        return "day"
    if headache_report(text) or water_target_query(text):
        return "nutrition"
    text = _positive_text(text)
    question = re.sub(r"^vita[ ,¿]+", "", text.strip("¿?¡! .,;"))
    # ASR puede separar saludo y pregunta con puntuación y palabras inciertas.
    if re.fullmatch(
        r"(?:(?:hola|hey|hi|hello)[ ,.!]*(?:vita[ ,.!]*)?(?:[a-z .]{1,40}[.,] *)?[¿ ]*)?"
        r"(?:(?:por )?donde (?:empiezo|comienzo)(?: hoy)?|where (?:do|should) i start(?: today)?)",
        question,
    ) and not re.search(r"\b(?:y|and|tambien|also|ademas|mi|my|no)\b", question):
        return "next_step"
    if re.fullmatch(
        r"(?:que me (?:falta|queda)(?: por hacer)?(?: hoy)?|"
        r"que (?:hago|debo hacer|puedo hacer|tengo que hacer) (?:ahora|hoy|despues|primero)|"
        r"cual es mi siguiente paso(?: hoy)?|que sigue(?: hoy| en mi plan)?|"
        r"what(?:'s| is) (?:my next step|next)(?: today| in my plan)?|"
        r"what (?:do|should|can) i do (?:next|now|first|today)|"
        r"what(?:'s| is) (?:left|still pending)(?: to do)?(?: today)?|"
        r"what do i have left(?: to do)?(?: today)?)",
        question.replace("\u2019", "'"),
    ):
        return "next_step"
    # Una comida concreta puede ser una continuación breve («¿Y el almuerzo?»).
    # La coincidencia completa evita capturar preguntas documentales o combinadas.
    if re.fullmatch(
        r"(?:(?:y|and|what about|how about) )?(?:(?:para|en|for) )?(?:(?:el|la|mi|my|the) )?"
        r"(?:desayuno|almuerzo|merienda|cena|breakfast|lunch|snack|dinner)(?: de hoy| today)?"
        r"(?:[?.] (?:explicame los detalles|explain the details))?"
        r"|que (?:hay (?:de|para) (?:el |la )?|toca (?:comer )?(?:en |para )?(?:el |la )?)?"
        r"(?:almuerzo|desayuno|ceno|cena|merienda)(?: hoy)?"
        r"|que (?:me toca |puedo |debo |voy a |hay para |toca |toca para )?"
        r"(?:almorzar|desayunar|cenar|merendar)(?: hoy)?",
        question,
    ):
        return "nutrition"
    # Atajo conservador: las peticiones coordinadas mantienen el planificador,
    # aunque sus partes parezcan compartir scope. No inferir una sola intención.
    coordinated = re.sub(
        r"\b(?:alimentos y (?:las )?porciones|foods? and (?:the )?portions?)\b", "", text
    )
    if unambiguous and re.search(r"\b(y|and|ademas|also|tambien|junto|plus)\b", coordinated):
        return None
    # Una pregunta conceptual/documental nunca se convierte en una lectura
    # personal por contener «tests», «ejercicios» o «rutina».
    personal = bool(
        re.search(
            r"\b(mi|mis|me|my|mine|tengo|asignad[oa]s?|assigned|hoy|today|pendientes?|"
            r"pending|para hoy|for today|que puedo|what can i)\b",
            text,
        )
    )
    if documentation_query(text) and not (
        personal and re.search(r"\b(plan|menu|almuerzo|lunch|podcast)\b", text)
    ):
        return None
    if not personal and not re.search(
        r"\b(abre|abrir|muestra|muestrame|ver|pon|reproduce|open|show|play|tasks|tareas)\b",
        text,
    ):
        return None
    patterns = {
        "nutrition": r"\b(almuerzo|almorzar|desayuno|desayunar|cena|cenar|merienda|merendar|"
        r"comida|comidas|menu|meal|meals|lunch|"
        r"breakfast|dinner|plan nutricional|plan de nutricion|nutrition plan|nutritional plan|"
        r"diet plan|meal plan|food plan|eating plan|alimentacion|mi dieta|my diet|dieta|diet|"
        r"que debo comer|que como|comer hoy|what should i eat|what do i eat|what to eat|"
        r"cual es mi plan|what is my plan|plan de hoy|plan del dia|mi plan de hoy|"
        r"my plan today|my plan for today)\b",
        "assessments": r"\b(test|tests|pruebas|evaluaciones|assessment|assessments)\b",
        "podcast": r"\b(podcast|podcasts)\b",
        "exercise": r"\b(ejercicios?|rutinas?|routines?|workouts?|exercises?|descanso|rest day|"
        r"entreno|entrenamiento|training)\b",
        "progress": r"\b(progreso|racha|xp|progress|streak|pasos|steps|recompensas?|rewards?)\b",
        "day": r"\b(para hoy|tengo hoy|my day|for today|tareas|tasks|"
        r"plan semanal|plan de la semana|weekly plan)\b",
    }
    scopes = [scope for scope, pattern in patterns.items() if re.search(pattern, text)]
    # «Mi almuerzo para hoy» pide una lectura, no además el resumen del día.
    # Conserva day si hay una petición propia de tareas/resumen junto al plan.
    if (
        unambiguous
        and len(scopes) > 1
        and "day" in scopes
        and not re.search(
            r"\b(tareas|tasks|my day)\b",
            text,
        )
    ):
        scopes.remove("day")
    if unambiguous and len(scopes) != 1:
        return None
    return next(iter(scopes), None)
