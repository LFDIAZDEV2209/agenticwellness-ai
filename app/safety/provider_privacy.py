"""Redacción en la frontera de proveedores. Los identificadores no son reversibles."""

import json
import re
import unicodedata
from contextvars import ContextVar

from app.core.config import get_settings


class ProviderPrivacyError(ValueError):
    """El contenido no tiene una representación redactable para el proveedor."""


_EMAIL = re.compile(r"[\w.!#$%&'*+/=?^_{|}~-]+@[\w-]+(?:\.[\w-]+)+", re.I)
_URL = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
_UUID = re.compile(r"(?i)\b(?:[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}|[a-f0-9]{32})\b")
_PHONE = re.compile(
    r"(?<![\w./-])(?!\d{4}-\d{2}-\d{2}\b|\d{2}-\d{2}-\d{4}\b)"
    r"(?:\+\s*)?(?:\(?\d\)?[ .()-]*){8,15}(?<![ .()-])(?![\w./-])"
)
_ID_LABEL = (
    r"(?:id(?:entificaci[oó]n|entifier)?(?:[ _-]+(?:de[ _-]+)?(?:la[ _-]+|el[ _-]+)?"
    r"(?:cuenta|persona|paciente|usuario|hilo|conversaci[oó]n|account|person|patient|user|"
    r"thread|conversation))?|(?:account|person|user|patient|thread|conversation)[ _-]*(?:id|number)"
    r"|(?:n[uú]mero de )?(?:cuenta|documento|c[eé]dula|pasaporte)|passport|dni|ssn|c\.?c\.?)"
)
_IDS = re.compile(
    rf"\b({_ID_LABEL})(\s*[:=#]\s*|\s+(?=[^\s,;]*\d))"
    r"(?:[A-Z]{1,5}\s+)?[\w-]+(?:[./][\w-]+)*",
    re.I,
)
_DATE_OF_BIRTH = re.compile(
    r"\b(fecha de nacimiento|date of birth|DOB)\s*[:=]?\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}",
    re.I,
)
_NAME_WORD = r"[^\W\d_][^\W\d_\u2019'-]*(?:[\u2019'-][^\W\d_]+)*"
_NAME_JOINER = r"(?:de la|de los|de las|del|de|y|da|dos|van|von)"
_NAME_LABEL = re.compile(
    r"\b(nombre(?: completo| del paciente)?|(?:patient |full |first |last )?name|"
    r"apellidos?|patient|paciente|usuario|user)\s*[:=]\s*"
    rf"{_NAME_WORD}(?:[ \t]+(?:{_NAME_JOINER}[ \t]+)?{_NAME_WORD}){{0,5}}?"
    r"(?=[,;.\n]|$|[ \t]+(?:con|tiene|presenta|reports|has|with)\b)",
    re.I,
)
_NAME_INTRO = re.compile(
    r"(?i:\b(?:me llamo|mi nombre es|my name is|i am called|se llama|soy|i am|"
    r"(?:el |la )?paciente|(?:the )?patient|sr\.|sra\.|dr\.|dra\.)[ \t]+)"
    r"(?!(?i:Vita|CoppAI|Agentic Wellness)\b)"
    r"(?:[A-ZÁÉÍÓÚÜÑÀÈÂÇ][^\W\d_]*(?:[\u2019'-][^\W\d_]+)*)"
    rf"(?:[ \t]+(?:{_NAME_JOINER}[ \t]+)?"
    r"[A-ZÁÉÍÓÚÜÑÀÈÂÇ][^\W\d_]*(?:[\u2019'-][^\W\d_]+)*){0,5}",
)
_ADDRESS = re.compile(
    r"\b(?:(?:direcci[oó]n(?: postal)?|domicilio|(?:home |mailing )?address)\s*[:=]\s*"
    r"[^,;\n]+(?:,[ \t]*(?!(?:correo|email|tel[eé]fono|phone|id|documento)\b)"
    r"[\w .#-]+){0,2}"
    r"|(?:calle|carrera|avenida|av\.?|cra\.?|diagonal|transversal|cll\.?)\s+"
    r"[\w -]{1,40}?\s*(?:#\s*\w+(?:\s*-\s*\w+)?|\d{1,5}(?:\s*-\s*\d{1,5})?)"
    r"|\d{1,6}\s+(?:[\w.'-]+\s+){1,5}(?:street|st\.?|avenue|ave\.?|road|rd\.?|"
    r"lane|ln\.?|drive|dr\.?|boulevard|blvd\.?|court|ct\.?)\b)",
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
_CLINICAL_NAMES = {"menus", "treatments", "batteries", "exercises", "foods", "tests"}
_TOOL_REFERENCE_FIELDS = {"id", "doseid"}
_JSON_FIELD = re.compile(r'"(?P<key>[\w-]+)"\s*:\s*(?P<value>"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?)')
tool_references: ContextVar[dict[str, str] | None] = ContextVar("tool_references", default=None)
_known_identifiers: ContextVar[tuple[str, ...]] = ContextVar("known_identifiers", default=())


def _key(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in normalized if char.isalnum())


def redact_text(value: str) -> str:
    """Conserva el texto clínico y sustituye identificadores reconocibles."""
    value = unicodedata.normalize("NFKC", value)
    value = "".join(char for char in value if unicodedata.category(char) != "Cf")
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
    value = _IDS.sub(r"\1\2[ID]", value)
    value = _DATE_OF_BIRTH.sub(r"\1: [FECHA DE NACIMIENTO]", value)
    value = _ADDRESS.sub("[DIRECCIÓN]", value)
    value = _PHONE.sub("[TELÉFONO]", value)
    value = _NAME_LABEL.sub(r"\1: [NOMBRE]", value)
    return _NAME_INTRO.sub("[NOMBRE]", value)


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
                clinical_names=embedded and normalized in _CLINICAL_NAMES,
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
