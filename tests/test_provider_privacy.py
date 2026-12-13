import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, ToolMessage
from openai import AsyncOpenAI

from app.api.main import create_app
from app.core.config import get_settings
from app.llm.factory import get_chat_model
from app.llm.tool_references import invoke_with_tool_references
from app.rag.embeddings import OpenAIEmbeddingsProvider
from app.safety.provider_privacy import ProviderPrivacyError, redact_provider_payload, redact_text
from app.voice.transcript import TranscriptUnavailableError, fetch_transcript

CAPTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "awa158_payload.json").read_text(encoding="utf-8")
)
MESSAGE = CAPTURE["messages"][0]["content"]
PII = (
    "Lucía Pérez",
    "lucia.perez@example.invalid",
    "+57 305 392 4819",
    "Calle 72 # 10-15",
    "CC-84123917",
    "ACC-42759",
    CAPTURE["user"],
    *CAPTURE["metadata"].values(),
)
CLINICAL = "diabetes tipo 2 y glucosa en ayunas de 120 mg/dL"

# Compatibilidad con el SDK local (httpx) y el de producción (httpx2).
anthropic_httpx = (
    httpx
    if issubclass(anthropic.DefaultAsyncHttpxClient, httpx.AsyncClient)
    else import_module("httpx2")
)


def assert_clean(payload):
    body = json.dumps(payload, ensure_ascii=False)
    for value in PII:
        assert value not in body
    assert CLINICAL in body


@pytest.fixture
def provider_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-test-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-key")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_redacts_full_capture_and_preserves_clinical_content():
    clean = redact_provider_payload(CAPTURE)
    assert_clean(clean)
    assert "user" not in clean
    assert "metadata" not in clean
    assert clean["messages"][0]["role"] == "user"
    assert redact_text(clean["messages"][0]["content"]) == clean["messages"][0]["content"]


def test_redacts_tool_json_and_prefixed_history():
    content = {
        "profile": {"firstName": "Lucía", "address": "unrecognized address", "ageYears": 42},
        "threadId": "opaque-key-7",
        "treatments": [{"id": "41" * 16, "name": "Metformina", "dosage": 500, "unit": "mg"}],
    }
    clean = json.loads(redact_text(json.dumps(content, ensure_ascii=False)))
    assert clean["profile"] == {
        "firstName": "[REDACTADO]",
        "address": "[REDACTADO]",
        "ageYears": 42,
    }
    assert clean["threadId"] == "[REDACTADO]"
    assert clean["treatments"][0]["name"] == "Metformina"
    assert clean["treatments"][0]["dosage"] == 500
    assert "Lucía" not in redact_text('Contexto recuperado: {"firstName": "Lucía"}')


def test_known_identifiers_in_prompt_are_removed_and_clinical_dates_are_kept():
    clinical = "Presión 120/80 mmHg el 2026-12-03 y 120 mg/dL el 03-12-2026."
    result = redact_provider_payload(
        {
            "messages": [{"role": "user", "content": f"{CAPTURE['user']}. {clinical}"}],
            "user": CAPTURE["user"],
        }
    )
    assert result["messages"][0]["content"] == f"[ID]. {clinical}"


def _openai_reply(content="OK", *, calls=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return httpx.Response(
        200,
        json={
            "id": "mock",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls" if calls else "stop",
                    "message": message,
                }
            ],
        },
    )


def _model_for_http(provider, client, *, streaming=False):
    model = get_chat_model(provider, model="gpt-4o-mini" if provider == "openai" else "claude-test")
    model = model.model_copy(update={"streaming": streaming})
    if provider == "openai":
        sdk = AsyncOpenAI(
            api_key="fake-test-key",
            base_url="https://openai.test/v1",
            http_client=client,
            max_retries=0,
        )
        model.root_async_client = sdk
        model.async_client = sdk.chat.completions
    else:
        model.__dict__["_async_client"] = anthropic.AsyncAnthropic(
            api_key="fake-test-key",
            base_url="https://anthropic.test",
            http_client=client,
            max_retries=0,
        )
    return model


async def test_openai_chat_and_sse_use_same_redaction(provider_settings):
    seen = []

    def transport(request):
        body = json.loads(request.content)
        seen.append(body)
        assert_clean(body)
        if not body.get("stream"):
            return _openai_reply()
        event = {
            "id": "mock",
            "object": "chat.completion.chunk",
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}],
        }
        return httpx.Response(
            200,
            text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
        model = _model_for_http("openai", http)
        assert (
            await model.ainvoke([HumanMessage(content=MESSAGE)], user=CAPTURE["user"])
        ).content == "OK"
        chunks = [str(part.content) async for part in model.astream(MESSAGE)]
    assert "OK" in "".join(chunks)
    assert len(seen) == 2


async def test_tool_reference_is_resolved_only_inside_server(provider_settings):
    original = "ad5f9cb7-a6f8-4491-bb5d-627801f11a99"
    alias = None

    def transport(request):
        nonlocal alias
        body = json.loads(request.content)
        assert_clean(body)
        assert original not in str(body)
        tool_message = body["messages"][-1]
        assert tool_message["tool_call_id"] == "call_local"
        item = json.loads(tool_message["content"])["data"]["items"][0]
        alias = item["id"]
        assert item["name"] == "[REDACTADO]"
        assert item["type"] == "lab_result"
        assert item["date"] == "2026-03-15T00:00:00Z"
        return _openai_reply(
            calls=[
                {
                    "id": "call_read",
                    "type": "function",
                    "function": {
                        "name": "read_my_document",
                        "arguments": json.dumps({"id": alias}),
                    },
                }
            ]
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
        model = _model_for_http("openai", http)
        answer = await invoke_with_tool_references(
            model,
            [
                HumanMessage(content=MESSAGE),
                ToolMessage(
                    name="list_my_documents",
                    tool_call_id="call_local",
                    content=json.dumps(
                        {
                            "status": "ok",
                            "data": {
                                "items": [
                                    {
                                        "id": original,
                                        "name": "Hemograma de Lucía Pérez.pdf",
                                        "type": "lab_result",
                                        "date": "2026-03-15T00:00:00Z",
                                    }
                                ]
                            },
                        }
                    ),
                ),
            ],
        )
    assert alias and alias != original
    assert answer.tool_calls[0]["args"] == {"id": original}


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("media_type", ["image_url", "input_audio", "file"])
async def test_block_flags_stop_multimodal_transport(
    provider_settings,
    monkeypatch,
    provider,
    media_type,
):
    settings = get_settings()
    monkeypatch.setattr(settings, "provider_privacy_block_remote_vision", True)
    monkeypatch.setattr(settings, "provider_privacy_block_external_voice", True)

    def reject(_request):
        pytest.fail("A binary payload reached the provider transport")

    sdk_http = anthropic_httpx if provider == "anthropic" else httpx
    async with sdk_http.AsyncClient(transport=sdk_http.MockTransport(reject)) as http:
        model = _model_for_http(provider, http)
        media = {
            "image_url": {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            "input_audio": {
                "type": "input_audio",
                "input_audio": {"data": "AAAA", "format": "wav"},
            },
            "file": {"type": "file", "file": {"file_data": "AAAA", "filename": "lab.pdf"}},
        }
        if provider == "anthropic" and media_type != "image_url":
            # Forma nativa del SDK Anthropic antes de serializar.
            media[media_type] = {"type": "document", "source": {"type": "text", "data": MESSAGE}}
        with pytest.raises(ProviderPrivacyError):
            await model.ainvoke(
                [HumanMessage(content=[{"type": "text", "text": MESSAGE}, media[media_type]])]
            )


@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_vision_http_preserves_image_and_redacts_text_by_default(
    provider_settings,
    monkeypatch,
    provider,
    blocked,
):
    settings = get_settings()
    assert not settings.provider_privacy_block_remote_vision
    if blocked:
        monkeypatch.setattr(settings, "provider_privacy_block_remote_vision", True)
    seen = []
    sdk_http = anthropic_httpx if provider == "anthropic" else httpx

    def transport(request):
        body = json.loads(request.content)
        assert_clean(body)
        assert "AAAA" in request.content.decode()
        seen.append(body)
        if provider == "openai":
            return _openai_reply()
        return sdk_http.Response(
            200,
            json={
                "id": "mock",
                "type": "message",
                "role": "assistant",
                "model": "claude-test",
                "content": [{"type": "text", "text": "OK"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    async with sdk_http.AsyncClient(transport=sdk_http.MockTransport(transport)) as http:
        model = _model_for_http(provider, http)
        message = HumanMessage(
            content=[
                {"type": "text", "text": MESSAGE},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ]
        )
        if blocked:
            with pytest.raises(ProviderPrivacyError, match="provider_media_blocked"):
                await model.ainvoke([message])
        else:
            await model.ainvoke([message])
    assert len(seen) == (0 if blocked else 1)


async def test_embeddings_redact_before_tokenization_for_document_and_queries(provider_settings):
    seen = []

    def transport(request):
        import tiktoken

        body = json.loads(request.content)
        tokenizer = tiktoken.encoding_for_model("text-embedding-3-small")
        for item in body["input"]:
            assert_clean(tokenizer.decode(item))
        seen.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
            },
        )

    fake = httpx.MockTransport(transport)
    import openai

    provider = OpenAIEmbeddingsProvider(model="text-embedding-3-small")
    with httpx.Client(transport=fake) as sync:
        provider._embeddings.client = openai.OpenAI(
            api_key="fake-test-key",
            base_url="https://openai.test/v1",
            http_client=sync,
        ).embeddings
        assert provider.embed_documents([MESSAGE])
        assert provider.embed_query(MESSAGE)
    async with httpx.AsyncClient(transport=fake) as http:
        provider._embeddings.async_client = openai.AsyncOpenAI(
            api_key="fake-test-key",
            base_url="https://openai.test/v1",
            http_client=http,
        ).embeddings
        assert await provider.aembed_query(MESSAGE)
    assert seen == ["/v1/embeddings"] * 3


def test_responses_api_image_url_string_is_preserved_with_vision_enabled(monkeypatch):
    data_url = "data:image/png;base64,AAAA"
    payload = {
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": MESSAGE},
                    {"type": "input_image", "image_url": data_url},
                ],
            }
        ]
    }
    clean = redact_provider_payload(payload)
    assert_clean(clean)
    assert clean["input"][0]["content"][1]["image_url"] == data_url

    monkeypatch.setattr(get_settings(), "provider_privacy_block_remote_vision", True)
    with pytest.raises(ProviderPrivacyError, match="provider_media_blocked"):
        redact_provider_payload(payload)


@pytest.mark.parametrize("supports_vita", [False, True])
def test_voice_legacy_and_native_session_blocked_before_transport(monkeypatch, supports_vita):
    from app.api.routes import voice

    monkeypatch.setattr(get_settings(), "provider_privacy_block_external_voice", True)

    async def reject(*args, **kwargs):
        pytest.fail("voice provider contacted")

    monkeypatch.setattr(voice, "create_signed_url", reject)
    monkeypatch.setattr("app.voice.vita_session.create_signed_url", reject)
    with TestClient(create_app()) as client:
        response = client.post(
            "/internal/voice/session",
            headers={"X-Internal-Key": get_settings().internal_api_key},
            json={
                "user_id": CAPTURE["user"],
                "patient_id": CAPTURE["metadata"]["patient_id"],
                "thread_id": CAPTURE["metadata"]["thread_id"],
                "supports_vita_voice": supports_vita,
            },
        )
    assert response.status_code == 503
    assert response.json() == {"detail": "voice_privacy_unavailable"}


async def test_external_voice_flag_blocks_transcript_download(monkeypatch):
    monkeypatch.setattr(get_settings(), "provider_privacy_block_external_voice", True)
    with pytest.raises(TranscriptUnavailableError, match="privacy_unavailable"):
        await fetch_transcript(
            SimpleNamespace(conversation_id=CAPTURE["metadata"]["conversation_id"])
        )


async def test_program_fallback_reapplies_redaction_and_does_not_log_error_body(
    provider_settings,
    monkeypatch,
    caplog,
):
    from app.api.routes import program_narrative

    seen = []

    def transport(request):
        body = json.loads(request.content)
        assert_clean(body)
        seen.append(request.url.host)
        if request.url.host == "anthropic.test":
            return anthropic_httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": f"temperature: Extra inputs {PII[1]}",
                    },
                },
            )
        return _openai_reply(json.dumps({"es": "Narrativa", "en": "Narrative"}))

    async with (
        anthropic_httpx.AsyncClient(transport=anthropic_httpx.MockTransport(transport)) as claude,
        httpx.AsyncClient(transport=httpx.MockTransport(transport)) as openai,
    ):
        app = create_app()
        app.dependency_overrides[program_narrative.get_narrative_model] = lambda: _model_for_http(
            "anthropic", claude
        )
        monkeypatch.setattr(
            program_narrative, "get_chat_model", lambda **_: _model_for_http("openai", openai)
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://ai.test"
        ) as caller:
            response = await caller.post(
                "/internal/program/assignment-narrative",
                headers={"X-Internal-Key": get_settings().internal_api_key},
                json={
                    "profile_snapshot": {
                        "account_id": CAPTURE["user"],
                        "firstName": PII[0],
                        "clinical_note": MESSAGE,
                    },
                    "proposal": {},
                    "source_refs": [],
                },
            )
    assert seen == ["anthropic.test", "openai.test"]
    assert response.status_code == 200
    assert response.json() == {"narratives": {"es": "Narrativa", "en": "Narrative"}}
    assert PII[1] not in caplog.text


async def test_classification_sends_alias_and_resolves_to_authorized_agent(
    provider_settings,
    monkeypatch,
):
    from app.vita import runtime
    from app.vita.routing import AuthorizedAgent, RoutingMetadata

    candidate = AuthorizedAgent(
        id="6fd3600b-6181-41c1-9d66-78cf49b03255",
        runtimeKey="clinical",
        name="Clínica",
        versionId="version-1",
        versionNumber=1,
        routing=RoutingMetadata(topics=["diabetes"]),
    )
    seen = []

    def transport(request):
        body = json.loads(request.content)
        assert_clean(body)
        assert candidate.id not in request.content.decode()
        catalog = json.loads(body["messages"][-1]["content"])["catalog"]
        seen.append(catalog[0]["agent_id"])
        return _openai_reply(json.dumps({"agent_id": seen[0]}))

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
        monkeypatch.setattr(runtime, "get_chat_model", lambda **_: _model_for_http("openai", http))
        assert await runtime.classify(MESSAGE, [candidate]) == candidate.id
    assert seen == ["agent_1"]


def test_external_voice_flag_blocks_existing_voice_callback(monkeypatch):
    from app.api.routes.vita_voice import require_voice_service

    monkeypatch.setattr(get_settings(), "provider_privacy_block_external_voice", True)
    app = create_app()
    app.dependency_overrides[require_voice_service] = lambda: None
    with TestClient(app) as client:
        response = client.post(
            "/internal/voice/v1/chat/completions",
            headers={
                "X-Vita-Session": "sample-session",
                "X-Vita-Conversation": CAPTURE["metadata"]["conversation_id"],
                "X-Vita-Turn": "1",
            },
            json={"messages": [{"role": "user", "content": MESSAGE}]},
        )
    assert response.status_code == 503
    assert response.json() == {"detail": "voice_privacy_unavailable"}


# ── Regresiones de la revisión: sobre-redacción y encabezados de laboratorio ──


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Paciente: JUAN PEREZ GOMEZ   Edad: 45 años   Sexo: M",
            "Paciente: [NOMBRE]   Edad: 45 años   Sexo: M",
        ),
        (
            "Nombre: María López Ruiz Identificación: 1020304050",
            "Nombre: [NOMBRE] Identificación: [ID]",
        ),
        ("PACIENTE:\tANA MARÍA DE LA CRUZ\tEdad: 30", "PACIENTE: [NOMBRE]\tEdad: 30"),
        ("Paciente: Juan Pérez Edad: 45", "Paciente: [NOMBRE] Edad: 45"),
        ("Paciente: JUAN  PEREZ   Edad: 45", "Paciente: [NOMBRE]   Edad: 45"),
        ("Nombre: lucía pérez Edad: 45", "Nombre: [NOMBRE] Edad: 45"),
        ("Nombre: María José de los Ángeles Pérez Gómez", "Nombre: [NOMBRE]"),
        ("Nombre: Juan y tengo dolor", "Nombre: [NOMBRE] y tengo dolor"),
        (
            "Nombres: Lucía Fernanda; Apellidos: Pérez Gómez",
            "Nombres: [NOMBRE]; Apellidos: [NOMBRE]",
        ),
    ],
)
def test_names_in_lab_report_headers_are_redacted(text, expected):
    assert redact_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mi celular es 3053924819", "Mi celular es [TELÉFONO]"),
        ("Llamar al 305 392 4819", "Llamar al [TELÉFONO]"),
        ("Fijo (601) 234-5678", "Fijo [TELÉFONO]"),
        ("Fijo 601 234 5678", "Fijo [TELÉFONO]"),
        ("Office (212) 555-0199", "Office [TELÉFONO]"),
        ("Office 212-555-0199 or 212.555.0199", "Office [TELÉFONO] or [TELÉFONO]"),
        ("WhatsApp +57 305 392 4819", "WhatsApp [TELÉFONO]"),
        ("teléfono: 2345678", "teléfono: [TELÉFONO]"),
        ("Tel. 4 23 45 67", "Tel. [TELÉFONO]"),
        ("my phone is 555 0199 123", "my phone is [TELÉFONO]"),
        ("Teléfono: 2345678  120  110  95 mg/dL", "Teléfono: [TELÉFONO]  120  110  95 mg/dL"),
        ("Teléfono: (212) 555-0199", "Teléfono: [TELÉFONO]"),
    ],
)
def test_phone_shapes_and_labeled_phones_are_redacted(text, expected):
    assert redact_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Hemoglobina 14.2 12.0 16.0 g/dL",
        "TSH 2.15 0.27 4.20",
        "Examen del 15.03.2024",
        "Glucosa en ayunas: 120 110 95",
        "User: Tengo dolor de cabeza desde ayer.",
        "Paciente: refiere mareo y náuseas.",
        "Ten en cuenta 3 tomas al día",
        "Inyectar 10 cc 2 veces al día",
        "I am Type 2 diabetic",
        "Soy Tipo 2 y tomo metformina",
        "Soy Diabético y el lunes tengo control",
        "El medicamento se llama Ozempic y se usa semanalmente.",
        "User: Hola Vita, ¿qué puedo desayunar?",
    ],
)
def test_reviewed_clinical_phrases_reach_the_model_unchanged(text):
    assert redact_text(text) == text


def test_patient_scope_system_prompt_is_unchanged():
    from app.agents.prompts import PATIENT_SCOPE_POLICY

    assert PATIENT_SCOPE_POLICY.startswith("VITA PATIENT SCOPE")
    assert redact_text(PATIENT_SCOPE_POLICY) == PATIENT_SCOPE_POLICY


ORDINARY_CLINICAL_TEXT = [
    # Filas de tablas de laboratorio y rangos de referencia.
    "Hemoglobina 14.2 12.0 16.0 g/dL",
    "Glucosa  98  70 - 100  mg/dL",
    "Colesterol total\t210\t< 200\tmg/dL",
    "Cl 98-106 mmol/L",
    "Leucocitos 7.500 4.500 11.000 /mm3",
    "Plaquetas 250000 150000 450000",
    "TSH 2.15 0.27 4.20 uUI/mL",
    "HbA1c 6.8 % (4.0 - 5.6)",
    # Fechas.
    "Examen del 15.03.2024",
    "Control el 2026-12-03 y el 03/12/2026",
    "Toma 03 12 2026 a las 08:30",
    # Dosis y pautas.
    "Metformina 850 mg cada 12 horas",
    "Insulina glargina 10 UI 1 vez al día",
    "Inyectar 10 cc 2 veces al día",
    "½ tableta en ayunas; vitamina D 50 µg",
    "Ten en cuenta 3 tomas al día",
    # Signos vitales y antropometría.
    "Presión 120/80 mmHg, FC 72 lpm, SpO2 98 %",
    "Peso 72.5 kg, talla 1.70 m, IMC 25.1 kg/m²",
    "Temperatura 36.8 °C",
    # Síntomas en español e inglés.
    "Tengo dolor de cabeza desde ayer y mareo al levantarme.",
    "Paciente: refiere mareo y náuseas.",
    "I have had chest pain for 2 days and my blood sugar was 180.",
    "I am Type 2 diabetic and take 500 mg twice a day.",
    "Corrí una carrera de 10 km y luego caminé 30 minutos.",
    "Had 2 abdominal CT scans last year.",
    # Montos.
    "La consulta costó 12.500.000 pesos",
    "Copago de $ 45.000 y cuota de 1,250.50 USD",
    # Mensajes con emojis.
    "Me siento mejor hoy \U0001f44d\U0001f3fd y mi familia "
    "\U0001f468\u200d\U0001f469\u200d\U0001f467 también",
]


@pytest.mark.parametrize("text", ORDINARY_CLINICAL_TEXT)
def test_ordinary_clinical_text_passes_unchanged(text):
    assert redact_text(text) == text


def test_unicode_output_is_not_compatibility_folded_but_hidden_chars_are_removed():
    dose = "\u00bd tableta, 50 \u00b5g, IMC 24 kg/m\u00b2"
    assert redact_text(dose) == dose
    family = "\U0001f468\u200d\U0001f469\u200d\U0001f467"
    assert redact_text(family) == family
    # El ZWJ fuera de emojis y los espacios de ancho cero sí se eliminan.
    assert redact_text("lu\u200bcia@exa\u200dmple.com") == "[EMAIL]"
    assert redact_text("demo\uff20example\uff0einvalid") == "[EMAIL]"
    assert redact_text("Paci\u200bente") == "Paciente"
    # La forma descompuesta sale compuesta (NFC).
    assert redact_text("Luci\u0301a") == "Luc\u00eda"


@pytest.mark.parametrize("address", ["Dirección: Cra. 7 # 45-10", "Dirección: Av. Boyacá 23-45"])
def test_redact_colombian_address_with_abbreviation(address):
    assert redact_text(f"{address}; TSH 2.15") == "[DIRECCIÓN]; TSH 2.15"


def test_redact_english_address_in_lowercase():
    assert redact_text("Vive en 123 main street") == "Vive en [DIRECCIÓN]"


def test_patient_document_titles_are_omitted_but_metadata_is_kept():
    payload = {
        "status": "ok",
        "data": {
            "items": [
                {
                    "id": "ad5f9cb7-a6f8-4491-bb5d-627801f11a99",
                    "name": "Hemograma de Lucía Pérez.pdf",
                    "type": "lab_result",
                    "date": "2026-03-15T00:00:00Z",
                    "status": "processed",
                },
                {
                    "id": "6fd3600b-6181-41c1-9d66-78cf49b03255",
                    "name": "Nombre: Lucía Pérez - resultados",
                    "type": "lab_result",
                    "date": "2026-03-16T00:00:00Z",
                    "status": "processed",
                },
            ],
            "total": 2,
            "page": 1,
            "pageSize": 20,
        },
        "profile": {"name": "Lucía Pérez"},
    }
    clean = json.loads(redact_text(json.dumps(payload, ensure_ascii=False)))
    items = clean["data"]["items"]
    assert items[0]["name"] == "[REDACTADO]"
    assert items[1]["name"] == "[REDACTADO]"
    assert items[0]["type"] == "lab_result"
    assert items[0]["date"] == "2026-03-15T00:00:00Z"
    assert clean["profile"]["name"] == "[REDACTADO]"


def test_patient_rag_metadata_is_hidden_in_the_provider_copy_only():
    from app.observability.executions import extract_rag_sources
    from app.rag.chunker import Chunk
    from app.rag.retriever import PgVectorRetriever, RetrievedChunk

    item = RetrievedChunk(
        Chunk(
            "chunk",
            "Glucosa en ayunas 98 mg/dL",
            {
                "title": "Hemograma de Lucía Pérez.pdf",
                "heading": "Lucía Pérez resultados",
                "origin": "patient",
                "date": "2026-03-15",
                "date_kind": "indexed",
            },
        ),
        score=0.8,
    )
    # El formateo del contexto no consulta ningún proveedor ni una base de datos.
    retriever = PgVectorRetriever(embeddings=object())
    reference = json.dumps([item.reference()], ensure_ascii=False)
    content = f"{retriever.format_context([item])}\n\n[FUENTES: {reference}]"
    message = ToolMessage(name="retrieve_knowledge", tool_call_id="call_rag", content=content)

    outbound = redact_text(message.content)

    assert "Lucía Pérez" not in outbound
    assert "Fuente: Documento personal" in outbound
    assert "2026-03-15" in outbound
    assert "Glucosa en ayunas 98 mg/dL" in outbound
    assert extract_rag_sources([message])[0]["title"] == "Hemograma de Lucía Pérez.pdf"


@pytest.mark.parametrize("unit", ["a", "1", "A", "a.", "1 ", "Aa ", "x@", "1-", "Nombre: A "])
def test_redaction_is_linear_on_long_unbroken_text(unit):
    import time

    text = unit * (200_000 // len(unit))
    started = time.perf_counter()
    redact_text(text)
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mi cédula es 1.020.304.050", "Mi cédula es [ID]"),
        ("my passport is AB123456", "my passport is [ID]"),
        ("documento no. 84123917", "documento no. [ID]"),
    ],
)
def test_id_label_followed_by_copula_is_redacted(text, expected):
    assert redact_text(text) == expected


@pytest.mark.parametrize("action", ["snooze_dose", "record_medication_dose"])
async def test_medication_reference_selects_occurrence_not_treatment(provider_settings, action):
    from app.vita.contracts import MedicationDose

    ids = [f"ad5f9cb7-a6f8-4491-bb5d-627801f11a9{i}" for i in range(3)]
    doses = [
        MedicationDose.model_validate(
            {
                "doseId": ids[n],
                "scheduledAt": f"2026-12-13T{n}0:00:00Z",
                "status": "pending",
                "occurredAt": None,
            }
        ).model_dump(mode="json")
        for n in (1, 2)
    ]
    result = {"status": "ok", "data": {"treatments": [{"id": ids[0], "doses": doses}]}}

    def transport(request):
        body = json.loads(request.content)
        assert all(i not in str(body) for i in ids)
        row = json.loads(body["messages"][-1]["content"])["data"]["treatments"][0]
        refs = [d["doseId"] for d in row["doses"]]
        assert refs[0] != refs[1]
        return _openai_reply(
            calls=[
                {
                    "id": "call_select",
                    "type": "function",
                    "function": {"name": action, "arguments": json.dumps({"dose_id": refs[1]})},
                }
            ]
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
        answer = await invoke_with_tool_references(
            _model_for_http("openai", http),
            [
                HumanMessage(content="Pospón el aviso 15 minutos"),
                ToolMessage(
                    name="get_my_medications", tool_call_id="call_local", content=json.dumps(result)
                ),
            ],
        )
    assert answer.tool_calls[0]["args"]["dose_id"] == ids[2]
