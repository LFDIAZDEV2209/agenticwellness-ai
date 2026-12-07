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
| Visión | app/api/routes/lab_exam.py y app/vita/attachment_context.py extraen localmente la capa de texto de PDFs. Con la configuración predeterminada, fotos y páginas escaneadas pueden llegar al proveedor. La narración de laboratorio es determinista y local. |
| Alimentos | El backend llama al servicio Food AI separado con metadatos de transporte neutros. Las políticas de fallback remoto se configuran en Food AI. |
| Voz y STT/TTS | La emisión de URLs firmadas, callbacks SSE y descarga de transcripciones siguen las políticas y comprobaciones existentes. El audio y las herramientas del SDK móvil circulan directamente a ElevenLabs. |
| TTS de mantenimiento | scripts/vita_voice_samples.py utiliza únicamente frases sintéticas fijas sin nombres. |

Los IDs del sobre interno sirven a autorización, historial y deduplicación.
El proveedor no recibe sus valores. Para seleccionar un documento o una toma,
el modelo recibe un alias aleatorio por invocación. La resolución vive en
memoria y verifica qué herramienta recibió ese alias antes de usarlo. Los
resultados de listado y lectura de documentos ocultan el título libre, que
puede contener el nombre del paciente. El tipo, la fecha y el estado se
conservan para distinguir los documentos. No se puede elegir por título.
En las referencias RAG del expediente, la copia que llega al proveedor usa
un título neutro y omite los encabezados originales. Las citas internas
autorizadas conservan sus datos.

Las nuevas ejecuciones guardan estado, duración, uso y códigos de error.
Las claves relacionales permanecen en la base interna para historial y
feedback. Se desactiva la traza de LangSmith durante todo el request,
incluido SSE.

## Controles optativos

- PROVIDER_PRIVACY_BLOCK_EXTERNAL_VOICE vale false por defecto. En true, la
  emisión de sesiones y el callback SSE devuelven 503. La sincronización de
  transcripciones reporta no disponibilidad sin contactar a ElevenLabs. Audio
  tipado a los modelos también queda bloqueado. Esto evita procesar voz y
  conversaciones identificables en el proveedor.
- PROVIDER_PRIVACY_BLOCK_REMOTE_VISION vale false por defecto. En true, el
  endpoint AI de laboratorio devuelve 503 para fotos y PDF sin capa de texto.
  Los adjuntos de imagen se marcan no disponibles y el chat continúa. La
  extracción de PDFs digitales se conserva. Las fotos y escaneos pueden
  contener datos identificables en los píxeles.

Los flags son independientes. Con ambos en false se mantiene el acceso
configurado por las políticas existentes, y el texto y los IDs se siguen
redactando en la frontera. Los flags no redactan audio ni píxeles. En backend
se usa ProviderPrivacy__BlockRemoteVision para bloquear Food AI si no se ha
verificado su modo local. Food AI documenta FOOD_AI_PROVIDER=legacy para
conservar el análisis de fotos con inferencia local, fuera de este repositorio.

La descarga de transcripciones usa el ID que emitió ElevenLabs para localizar
su conversación. Los IDs internos de cuenta, paciente e hilo quedan en el
servidor.

## Evidencia y límites

El fixture tests/fixtures/awa158_payload.json reconstruye las categorías
indicadas en el ticket. El test de frontera inspecciona el cuerpo con
MockTransport. La solicitud redactada conserva el contexto clínico.

> Nombre: [NOMBRE]; correo: [EMAIL]; teléfono: [TELÉFONO]; [DIRECCIÓN]; documento: [ID]; ID de cuenta: [ID]. Tengo diabetes tipo 2 y glucosa en ayunas de 120 mg/dL.

La redacción prioriza no alterar el texto clínico. Los números sin etiqueta
solo se tratan como teléfono con forma de teléfono (prefijo `+`, móvil 3xx,
fijo 60x, `(xxx) xxx-xxxx`, `xxx-xxx-xxxx`), igual que el backend; series de
medidas, decimales, fechas con puntos y montos pasan intactos. Los nombres se
detectan tras etiquetas explícitas (`Nombre:`, `Apellidos:`), que aceptan
minúsculas en campos delimitados, o tras `Paciente:`/`User:` con dos o más
palabras capitalizadas. Una tabulación o la siguiente etiqueta corta el nombre. La
salida se normaliza en NFC (no NFKC) y se eliminan caracteres invisibles de
formato salvo el ZWJ dentro de emojis. Todos los patrones están acotados y su
costo es lineal con el largo del texto. El `name` de registros clínicos como
medicamentos y menús pasa por la misma redacción en vez de ocultarse.

El texto libre puede contener nombres sin contexto, domicilios atípicos,
datos ofuscados y combinaciones de atributos clínicos reidentificables. La
redacción léxica requiere validación adicional antes de certificar
anonimización. Los datos históricos requieren revisar retención por separado.
Las sesiones ElevenLabs emitidas previamente conservan las capacidades del
SDK móvil hasta que venzan o se revoquen fuera de estos repositorios.
