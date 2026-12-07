"""Redacción en la frontera de proveedores. Los identificadores no son reversibles."""

import json
import re
import unicodedata
from contextvars import ContextVar

from app.core.config import get_settings


class ProviderPrivacyError(ValueError):
    """El contenido no tiene una representación redactable para el proveedor."""


# Todas las repeticiones están acotadas y cada patrón arranca en una etiqueta o en
# un borde de token; la anticipación `(?=[...])` inicial deja que el motor descarte
# posiciones sin probar el patrón completo. El costo es lineal en textos largos.
_EMAIL = re.compile(
    r"(?<![\w.!#$%&'*+/=?^_{|}~-])[\w.!#$%&'*+/=?^_{|}~-]{1,64}[@\uff20]"
    r"[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}"
)
_URL = re.compile(r"(?i)(?=[hw])\b(?:https?://|www\.)[^\s<>\"']+")
_UUID = re.compile(
    r"(?i)(?<![\w-])(?:[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{32})(?![\w-])"
)
# Mismo criterio que el backend (.NET): con etiqueta se acepta cualquier forma de
# 7-15 dígitos; sin etiqueta solo formas de teléfono, nunca series de medidas,
# decimales, fechas con puntos o montos con separador de miles.
_LABELED_PHONE = re.compile(
    r"(?=[tcmwp])\b((?:tel[eé]fono|tel|celular|cel|m[oó]vil|whats ?app|phone|mobile|cell)"
    r"\.?\s{0,3}(?:[:=#]|es|is)?\s{0,3})\+?\d(?:[ .()-]{0,2}\d){6,14}(?!\d)",
    re.I,
)
_PHONE = re.compile(
    r"(?=[+(\d])(?<![\w+.,/-])"
    r"(?:\+[ ]{0,2}\d(?:[ .()-]{0,2}\d){6,14}"
    r"|\(?60\d\)?[ .-]?\d{3}[ .-]?\d{4}"
    r"|3\d{2}[ .-]?\d{3}[ .-]?\d{4}"
    r"|\(\d{3}\)[ ]{0,2}\d{3}[ .-]?\d{4}"
    r"|\d{3}[.-]\d{3}[.-]\d{4})"
    r"(?![\w/-]|[.,]\d)"
)
# Etiquetas inequívocas: el valor debe tener dígitos, tras ':' / '#' o con 4+ dígitos.
_STRONG_ID_LABEL = (
    r"identificaci[oó]n|identifier"
    r"|id[ _-]+(?:de[ _-]+)?(?:la[ _-]+|el[ _-]+)?(?:cuenta|persona|paciente|usuario|hilo|"
    r"conversaci[oó]n|account|person|patient|user|thread|conversation)"
    r"|(?:account|person|user|patient|thread|conversation)[ _-]*(?:id|number)"
    r"|n[uú]mero de (?:cuenta|documento|identificaci[oó]n)"
    r"|documento(?: de identidad)?|c[eé]dula(?: de ciudadan[ií]a)?|pasaporte|passport"
    r"|dni|ssn"
)
# Palabras ambiguas ("ten en cuenta 3", "10 cc 2 veces"): exigen ':' / '#' o un
# número de documento de 6+ dígitos.
_WEAK_ID_LABEL = r"id|cuenta|c\.?c\.?"
_ID_VALUE = r"(?:[A-Z]{1,5}[ \t]{1,3}(?=\d))?(?=[\w./-]{0,40}\d)[\w-]{1,40}(?:[./][\w-]{1,40}){0,6}"
_IDS = re.compile(
    r"(?=[iaputcnds])\b(?:"
    rf"({_STRONG_ID_LABEL})([ \t]*[:=#][ \t]*"
    rf"|[ \t]{{1,3}}(?:(?:es|is|no\.?)[ \t]{{1,3}})?(?=(?:[\w./-]{{0,40}}?\d){{4}}))"
    rf"|({_WEAK_ID_LABEL})(?!\w)([ \t]*[:=#][ \t]*|[ \t]{{1,3}}(?=\d{{6}}))"
    rf"){_ID_VALUE}",
    re.I,
)
_DATE_OF_BIRTH = re.compile(
    r"(?=[fd])\b(fecha de nacimiento|date of birth|DOB)\s{0,3}[:=]?\s{0,3}"
    r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}",
    re.I,
)
# Una palabra de nombre: Capitalizada o en MAYÚSCULAS, completa, que no sea la
# siguiente etiqueta ("Edad:") ni un saludo o el nombre del asistente.
_UPPER = "A-ZÀ-ÖØ-Þ"
_NAME_WORD = (
    r"(?!(?i:vita|coppai|agentic|wellness|hola|hello|hi|hey|buen[oa]s?|gracias|thanks?)\b)"
    rf"[{_UPPER}][^\W\d_]{{0,30}}(?:['\u2019-][^\W\d_]{{1,30}}){{0,2}}"
    r"(?![\w'\u2019-])(?![ \t]*[:=])"
)
_NAME_JOINER = r"(?i:de la|de las|de los|del|de|y|da|das|do|dos|van der|van|von)"


def _name(words: int) -> str:
    """Entre `words` y 4 palabras separadas por un solo espacio (2+ espacios o un tab
    separan columnas). La repetición es posesiva: no se devuelve un nombre parcial."""
    return rf"{_NAME_WORD}(?:[ ](?:{_NAME_JOINER}[ ])?{_NAME_WORD}){{{words - 1},3}}+"


_EXPLICIT_NAME_LABEL = (
    r"nombres?(?: completo| y apellidos?| del paciente| de la paciente| del usuario)?"
    r"|apellidos?|(?:patient |full |first |last )?name"
)
# Etiquetas genéricas: solo con ':' y un nombre de 2-4 palabras, para no tomar
# "Paciente: refiere mareo" ni "User: Tengo dolor" por un nombre.
_WEAK_NAME_LABEL = r"paciente|patient|usuario|user"
_NAME_LABEL = re.compile(
    rf"(?=[nafpluNAFPLU])(?i:\b({_EXPLICIT_NAME_LABEL})[ \t]{{0,8}}[:=][ \t]{{0,8}}){_name(1)}"
    rf"|(?=[puPU])(?i:\b({_WEAK_NAME_LABEL})[ \t]{{0,8}}:[ \t]{{0,8}}){_name(2)}"
)
# "I am" no es disparador ("I am Type 2 diabetic"); un nombre seguido de un número
# tampoco ("Soy Tipo 2").
_NAME_INTRO = re.compile(
    r"(?=[MmIiSsLlCcEeTtDd])"
    r"((?:(?i:\b(?:me llamo|mi nombre es|my name is|i am called|i'm called|se llama|"
    r"ll[aá]mame|call me))|\b[Ss]oy|\b(?:[Ee]l|[Ll]a) paciente|\b[Tt]he patient"
    r"|\b(?:[Ss]r|[Ss]ra|[Dd]r|[Dd]ra|Mr|Mrs|Ms)\.)[ \t]{1,3})"
    rf"{_name(1)}(?![ \t]*\d)"
)
_CAPITAL = f"(?-i:[{_UPPER}])"
_ADDRESS = re.compile(
    r"(?=[dhmackt\d])"
    r"(?:\b(?:direcci[oó]n(?: postal| de residencia)?|domicilio|(?:home |mailing )?address)"
    r"[ \t]{0,3}[:=][ \t]{0,3}"
    r"(?:(?![ \t]{2}|\t|\.\s|[ \t][^\W\d_]{1,30}[ \t]?:)[^,;\n]){1,120}"
    rf"(?:,[ \t]{{0,3}}{_CAPITAL}[\w#-]{{0,30}}(?:[ ]{_CAPITAL}[\w#-]{{0,30}}){{0,2}}){{0,2}}"
    # Placa colombiana: "Calle 72 # 10-15", "Cra 7 No. 45-10", "Av. Boyacá 23-45".
    r"|\b(?:calle|cl|cll|carrera|cra|kra?|avenida|av|diagonal|dg|transversal|tv)\.?[ \t]{1,3}"
    r"(?:\d{1,3}(?!\d)(?:[ \t]?[a-z](?!\w))?(?:[ \t]?bis)?"
    rf"|{_CAPITAL}\w{{1,20}}(?:[ ]{_CAPITAL}\w{{1,20}}){{0,2}})[ \t]{{0,3}}"
    r"(?:(?:#|n[°ºo]\.?)[ \t]{0,3}\d{1,4}[a-z]?(?:[ \t]{0,3}-[ \t]{0,3}\d{1,4})?"
    r"|\d{1,4}[a-z]?[ \t]{0,3}-[ \t]{0,3}\d{1,4})"
    rf"|\b\d{{1,6}}[ \t]{{1,3}}(?:{_CAPITAL}[\w.'-]{{0,30}}[ \t]{{1,3}}){{1,4}}"
    r"(?-i:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct"
    r"|street|avenue|road|lane|boulevard)\b\.?)",
    re.I,
)
_JSON_START = re.compile(r"^\s*[\[{]")
_MEDIA_TYPES = {
    "audio",
    "image",
    "imageurl",
    "inputaudio",
    "inputimage",
    "inputfile",
    "file",
    "document",
    "video",
    "media",
    "imagefile",
    "inline",
    "base64",
    "fileurl",
}
_MEDIA_KEYS = {"imageurl", "inputaudio", "inputimage", "audio", "file"}
_AUDIO_TYPES = {"audio", "inputaudio"}
_MEDIA_DATA_KEYS = {
    "url",
    "imageurl",
    "fileurl",
    "data",
    "filedata",
    "imagedata",
    "audiodata",
    "videodata",
}
_DATA_URI = re.compile(r"(?i)data:[^,\s]+;base64,[a-z0-9+/=_-]+")
_STABLE_IDS = {
    "id",
    "userid",
    "patientid",
    "personid",
    "accountid",
    "subjectid",
    "customerid",
    "memberid",
    "employeeid",
    "threadid",
    "conversationid",
    "sessionid",
    "executionid",
    "messageid",
    "providerconversationid",
    "externalid",
    "documentid",
    "attachmentid",
    "subjectpatientid",
    "accountnumber",
    "resourceid",
    "doseid",
    "channelmessageid",
    "waid",
    "safetyidentifier",
    "promptcachekey",
    "previousresponseid",
    "identitydocument",
    "identificationnumber",
    "recordnumber",
    "documentnumber",
    "dni",
    "passport",
    "passportnumber",
    "cedula",
    "ssn",
    "mrn",
}
_IDENTITY_FIELDS = _STABLE_IDS | {
    "name",
    "nombre",
    "fullname",
    "firstname",
    "middlename",
    "lastname",
    "surname",
    "givenname",
    "familyname",
    "patientname",
    "personname",
    "nombrecompleto",
    "apellido",
    "apellidos",
    "email",
    "emailaddress",
    "correo",
    "correoelectronico",
    "phone",
    "phonenumber",
    "telephone",
    "mobile",
    "mobilephone",
    "telefono",
    "celular",
    "address",
    "streetaddress",
    "addressline1",
    "addressline2",
    "direccion",
    "domicilio",
    "postalcode",
    "zipcode",
    "birthdate",
    "dateofbirth",
    "fechadenacimiento",
    "dob",
}
# Colecciones cuyo `name` es el título de un registro (medicamento, menú, documento),
# no de una persona: el valor pasa por redact_text en lugar de ocultarse completo, para
# que el modelo pueda elegir el registro (p. ej. `items` de list_my_documents).
_TITLE_COLLECTIONS = {
    "menus",
    "treatments",
    "batteries",
    "exercises",
    "foods",
    "tests",
    "items",
    "documents",
    "document",
    "files",
    "attachments",
}
_TOOL_REFERENCE_FIELDS = {"id", "doseid"}
_JSON_FIELD = re.compile(r'"(?P<key>[\w-]+)"\s*:\s*(?P<value>"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?)')
tool_references: ContextVar[dict[str, str] | None] = ContextVar("tool_references", default=None)
_known_identifiers: ContextVar[tuple[str, ...]] = ContextVar("known_identifiers", default=())


def _key(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in normalized if char.isalnum())


# Caracteres de formato (categoría Unicode Cf). Son invisibles y permiten partir un
# identificador para evadir los patrones, así que se eliminan, salvo el ZWJ entre
# emojis y las etiquetas de las banderas de subdivisión (🏴 + U+E0020..E007F).
_FORMAT_CHARS = re.compile(
    "[­؀-؅؜۝܏࢐࢑࣢᠎​-‏"
    "‪-‮⁠-⁤⁦-⁯﻿￹-￻\U000110bd\U000110cd"
    "\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001"
    "\U000e0020-\U000e007f]"
)
_EMOJI_MODIFIERS = {"️", "⃣"}


def _is_emoji(char: str) -> bool:
    return char in _EMOJI_MODIFIERS or unicodedata.category(char) in {"So", "Sk"}


def _keep_format_char(match: re.Match) -> str:
    char, start, text = match[0], match.start(), match.string
    before = text[start - 1] if start else ""
    if char == "‍":
        after = text[start + 1] if start + 1 < len(text) else ""
        return char if before and after and _is_emoji(before) and _is_emoji(after) else ""
    if "\U000e0020" <= char <= "\U000e007f":
        return char if before == "\U0001f3f4" or "\U000e0020" <= before <= "\U000e007f" else ""
    return ""


def _normalize(value: str) -> str:
    # NFC solo compone acentos: no reescribe texto visible (½, µg, kg/m²) como NFKC.
    # Los patrones usan \d y \w, que ya reconocen dígitos y letras de ancho completo.
    return _FORMAT_CHARS.sub(_keep_format_char, unicodedata.normalize("NFC", value))


def redact_text(value: str) -> str:
    """Conserva el texto clínico y sustituye identificadores reconocibles."""
    value = _normalize(value)
    for identifier in _known_identifiers.get():
        value = re.sub(re.escape(identifier), "[ID]", value, flags=re.I)
    value = _DATA_URI.sub("[ARCHIVO ADJUNTO]", value)
    if _JSON_START.match(value):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            pass
        else:
            if isinstance(parsed, (dict, list)):
                return json.dumps(_redact(parsed, embedded=True), ensure_ascii=False)
    value = _JSON_FIELD.sub(
        lambda match: (
            f'"{match["key"]}": "[REDACTADO]"'
            if _key(match["key"]) in _IDENTITY_FIELDS
            else match[0]
        ),
        value,
    )
    value = _EMAIL.sub("[EMAIL]", value)
    value = _URL.sub("[ENLACE]", value)
    value = _UUID.sub("[ID]", value)
    value = _IDS.sub(lambda match: f"{match[1] or match[3]}{match[2] or match[4]}[ID]", value)
    value = _DATE_OF_BIRTH.sub(r"\1: [FECHA DE NACIMIENTO]", value)
    value = _ADDRESS.sub("[DIRECCIÓN]", value)
    value = _LABELED_PHONE.sub(r"\1[TELÉFONO]", value)
    value = _PHONE.sub("[TELÉFONO]", value)
    value = _NAME_LABEL.sub(lambda match: f"{match[1] or match[2]}: [NOMBRE]", value)
    return _NAME_INTRO.sub(r"\1[NOMBRE]", value)


def _check_media_policy(kind: str) -> None:
    settings = get_settings()
    blocked = (
        settings.provider_privacy_block_external_voice
        if kind in _AUDIO_TYPES
        else settings.provider_privacy_block_remote_vision
    )
    if blocked:
        raise ProviderPrivacyError("provider_media_blocked")


def _redact(
    value,
    *,
    embedded: bool = False,
    schema: bool = False,
    clinical_names: bool = False,
    media: bool = False,
):
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [
            _redact(
                item, embedded=embedded, schema=schema, clinical_names=clinical_names, media=media
            )
            for item in value
        ]
    if not isinstance(value, dict):
        return value

    kind = value.get("type")
    if not schema and not embedded and not media and isinstance(kind, str):
        kind_key = _key(kind)
        if kind_key in _MEDIA_TYPES:
            _check_media_policy(kind_key)
            media = True
    protocol_tool = not embedded and (
        (
            isinstance(kind, str)
            and kind
            in {
                "tool_use",
                "function",
                "function_call",
                "custom_tool_call",
            }
        )
        or ("function" in value and "id" in value)
    )
    result = {}
    for key, item in value.items():
        normalized = _key(key)
        media_field = not schema and not embedded and normalized in _MEDIA_KEYS
        if media_field and not media:
            _check_media_policy(normalized)
        references = tool_references.get() or {}
        if (
            embedded
            and normalized in _TOOL_REFERENCE_FIELDS
            and isinstance(item, str)
            and item in references
        ):
            result[key] = item
        elif (
            embedded
            and normalized in _IDENTITY_FIELDS
            and not (normalized == "name" and clinical_names)
        ):
            result[key] = "[REDACTADO]"
        elif not schema and (
            (normalized in _STABLE_IDS and not (normalized == "id" and protocol_tool))
            or normalized in {"metadata", "user"}
            or (normalized == "name" and ("role" in value or "content" in value))
        ):
            continue
        elif not embedded and normalized == "store":
            result[key] = False
        elif not embedded and normalized in {"toolcallid", "tooluseid", "callid"}:
            # Correlación del protocolo generada por el proveedor en la misma llamada.
            result[key] = item
        elif protocol_tool and normalized == "id":
            result[key] = item
        elif (
            (media or media_field)
            and kind != "text"
            and normalized in _MEDIA_DATA_KEYS
            and isinstance(item, str)
        ):
            # Las partes tipadas usan datos codificados o URLs de transporte del SDK.
            result[key] = item
        elif media and normalized == "filename":
            result[key] = "attachment.pdf"
        else:
            result[redact_text(key) if embedded else key] = _redact(
                item,
                embedded=embedded
                or normalized in {"arguments", "toolinput"}
                or (protocol_tool and normalized == "input"),
                schema=schema
                or (
                    not embedded
                    and normalized
                    in {
                        "tools",
                        "responseformat",
                        "outputformat",
                        "outputconfig",
                        "textformat",
                        "inputschema",
                    }
                ),
                clinical_names=embedded and normalized in _TITLE_COLLECTIONS,
                media=media or media_field,
            )
    return result


def redact_provider_payload(payload: dict, *, context: dict | None = None) -> dict:
    """Redacta el JSON ya construido por el adaptador antes de invocar el SDK."""
    metadata = payload.get("metadata")
    scopes = (payload, metadata if isinstance(metadata, dict) else {}, context or {})
    identifiers = {
        item
        for scope in scopes
        for key, item in scope.items()
        if (_key(key) in _STABLE_IDS or _key(key) == "user")
        and isinstance(item, str)
        and len(item) >= 8
    }
    # LangGraph aplica el namespace usuario::hilo en memoria.
    identifiers.update(
        part
        for identifier in tuple(identifiers)
        for part in identifier.split("::")
        if len(part) >= 8
    )
    token = _known_identifiers.set(tuple(sorted(identifiers, key=lambda item: (-len(item), item))))
    try:
        return _redact(payload)
    finally:
        _known_identifiers.reset(token)
