# AWA-158 · Privacidad en la frontera de IA

La fábrica aplica la política al JSON de OpenAI y Anthropic antes de iniciar
HTTP. Cubre completions, SSE, herramientas, respuestas estructuradas y
reintentos con otro modelo. Las consultas y documentos de embeddings se
redactan antes de tokenizar. El proveedor hash se ejecuta en local.

| Ruta | Construcción y salida |
| --- | --- |
| Chat, SSE y WhatsApp | app/api/routes/chat.py → app/graph/nodes.py → app/vita/context_builder.py. Incluye historial, memoria, adjuntos de texto y resultados de herramientas. app/graph/subgraphs/rag_agent.py usa la misma fábrica. El supervisor de app/orchestration/router.py decide localmente. |
| Clasificación Vita | app/vita/runtime.py arma mensajes para clasificación estructurada. |
| Planes, traducción, evaluaciones, nutrición, resumen y narrativa | app/services/{plan_generation,content_translation,assessment_analysis,nutrition_draft,patient_summary,program_narrative}.py arma mensajes. app/api/routes/program_narrative.py reintenta en OpenAI tras un rechazo de temperatura de Anthropic. Nutrición y resumen incluyen degradaciones locales. |
| RAG e ingestión | app/rag/{ingest,patient_ingest,retriever}.py → app/rag/embeddings.py. El chunk original queda en el almacén interno autorizado. El texto recuperado pasa de nuevo por la redacción al entrar al prompt. |
| Visión | app/api/routes/lab_exam.py y app/vita/attachment_context.py extraen localmente la capa de texto de PDFs. El adaptador bloquea imágenes y páginas escaneadas. Los consumidores conservan los estados de documento no legible o no disponible. La narración de laboratorio es determinista y local. |
| Alimentos | El backend bloquea el POST al servicio Food AI separado, cuyo contrato contempla dos proveedores remotos y un fallback local. |
| Voz y STT/TTS | Se bloquean nuevas URLs firmadas, el callback SSE y la descarga de transcripciones por ID de conversación. En la arquitectura anterior el audio y las herramientas del SDK móvil iban directamente a ElevenLabs. |
| TTS de mantenimiento | scripts/vita_voice_samples.py utiliza únicamente frases sintéticas fijas sin nombres. |

Los IDs del sobre interno sirven a autorización, historial y deduplicación.
El proveedor no recibe sus valores. Para seleccionar un documento o una toma,
el modelo recibe un alias aleatorio por invocación. La resolución vive en
memoria y verifica qué herramienta recibió ese alias antes de usarlo.

Las nuevas ejecuciones guardan estado, duración, uso y códigos de error.
Las claves relacionales permanecen en la base interna para historial y
feedback. Se desactiva la traza de LangSmith durante todo el request,
incluido SSE.

## Evidencia y límites

El fixture tests/fixtures/awa158_payload.json reconstruye las categorías
indicadas en el ticket. El test de frontera inspecciona el cuerpo con
MockTransport. La solicitud redactada conserva el contexto clínico.

> Nombre: [NOMBRE]; correo: [EMAIL]; teléfono: [TELÉFONO]; [DIRECCIÓN]; documento: [ID]; ID de cuenta: [ID]. Tengo diabetes tipo 2 y glucosa en ayunas de 120 mg/dL.

El texto libre puede contener nombres sin contexto, domicilios atípicos,
datos ofuscados y combinaciones de atributos clínicos reidentificables. La
redacción léxica requiere validación adicional antes de certificar
anonimización. Los datos históricos requieren revisar retención por separado.
Las sesiones ElevenLabs emitidas previamente conservan las capacidades del
SDK móvil hasta que venzan o se revoquen fuera de estos repositorios.
