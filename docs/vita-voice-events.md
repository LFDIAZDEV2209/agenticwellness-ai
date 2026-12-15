# Eventos técnicos de Vita por voz

Etapas de un turno de voz que el event log por turno (`ai.vita_turns`) no puede guardar: las de la API y el teléfono, que llegan después del cierre, y las de turnos rechazados antes de generar. Cambio OpenSpec: `vita-observabilidad`.

## Qué se guarda

Tabla `ai.vita_voice_events`: sesión de voz, ordinal, contador del proveedor, origen, etapa, código, motivo, milisegundos, pantalla, herramienta, cantidad, idioma, versión y marca de prueba. No hay columna de paciente, usuario ni hilo, ni ningún campo de texto libre.

Etapas y códigos: `app/observability/voice-events.json`. `ok` y `fail` separan lo normal de lo que cuenta como fallo. `sources` dice quién puede emitir cada etapa. Pantallas y herramientas salen de `app/vita/pilot-catalog.json`.

Caducan a los 90 días y se borran con su sesión. La tabla no admite `UPDATE`.

## Ingesta

`POST /internal/vita/observability/events`, con `X-Internal-Key`.

```json
{
  "source": "app",
  "sessionId": "…",
  "userId": "…",
  "release": "1.8.0",
  "events": [
    { "id": "uuid", "stage": "card_shown", "code": "shown", "seq": 0, "elapsedMs": 812, "screen": "wellness-diet", "tool": "record_meal" }
  ]
}
```

- **Sesión:** `sessionId` con `userId`, que la API toma del JWT, o `sessionToken`, el contexto firmado que recibe el proxy. El contexto no se guarda.
- **Turno:** `ordinal` o `providerTurn`, solo desde la API. El contador del proveedor se repite entre turnos; con `ordinal` la asignación es exacta. Sin ninguno se usa el último turno admitido.
- **Sesión cerrada:** durante los cinco minutos siguientes a su vencimiento se aceptan `session_close` y `connection`.
- **Contexto no verificable:** solo se guardan las etapas `proxy` y `capture`, sin sesión.
- **Motivo:** `reason` es opcional. En el proxy lleva la fase del corte o el código del rechazo. Un motivo fuera de la lista se guarda como `unknown`, para no perder el fallo.

Responde `202` con `accepted` y `discarded`. Un evento fuera del catálogo se descarta sin registrar su contenido; los demás del lote se guardan. Topes: 50 por envío y 500 por sesión.

### Repeticiones

El proveedor reintenta y el teléfono puede reenviar. Hay dos protecciones:

- **`id`:** el mismo evento reenviado no se duplica, aunque entretanto haya empezado otro turno.
- **Sesión, origen, turno, etapa, `seq`, código y motivo:** un reintento con el mismo resultado cuenta una vez. Si el resultado cambia, por ejemplo un rechazo y luego un turno completo, se guardan los dos.

`seq` numera desde 0 las repeticiones de una misma etapa dentro del turno, como los gestos. La fija quien emite. Sin sesión verificable solo protege el `id`.

### Retornos de pantalla rechazados

Cuando el proveedor devuelve el resultado de `vita_ui` y no pasa la comprobación, la IA responde 200 y pide repetir la orden. El proxy lo ve como `completed`: solo la etapa `ui_return` muestra el fallo.

El código es el de `vita_ui_return_invalid`: `invalid_ui_binding` (la firma no casa), `invalid_ui_call`, `invalid_ui_history`, `invalid_ui_json`, `invalid_ui_pair`, `invalid_ui_payload` o `ui_step_not_pending` (no había un paso esperando respuesta). Con `invalid_ui_binding` y `ui_step_not_pending`, `reason` une tres datos del diagnóstico, en este orden:

| Dato | Valores |
| --- | --- |
| Identificador de la llamada | `own` (el emitido), `cut` (el emitido, recortado), `foreign` |
| Historial respecto al turno admitido | `same`, `changed`, `unknown` |
| Cambio que explica el rechazo | `prefix`, `args`, `none` |

El identificador es solo diagnóstico: el proveedor lo cambia siempre y no decide el rechazo. Por ejemplo, `foreign_same_args`: volvió con otro identificador y otros argumentos. Si el retorno no se puede leer, `unreadable`. El paso, la longitud y la forma de los argumentos siguen solo en el log.

### Piloto sin contexto

Si la sesión del piloto no se puede leer, Vita responde hablando, no mueve la pantalla y el turno acaba como `completed`. La etapa `pilot_context` lo muestra como fallo, `unavailable`:

| Motivo | Quién | Qué pasó |
| --- | --- | --- |
| `decrypt` | API | No pudo descifrar la sesión; por ejemplo, un despliegue cambió la clave durante la llamada |
| `store` | API | Falló el almacén |
| `upstream_error` | IA | La API respondió con error |
| `transport` | IA | La API no respondió |

El evento de la API lleva su versión, y así se liga el fallo al despliegue. No se registra la falta de sesión: es normal si la app no usa el piloto.

### Eventos perdidos

La captura es de mejor esfuerzo y puede descartar. Quien emite cuenta lo que perdió y lo envía como `capture/lost`, con `amount`, cuando la IA vuelve a responder. Se guarda sin sesión ni turno. `amount` es obligatorio en esa etapa y se rechaza en las demás. La suma es un mínimo: lo que sigue en memoria al parar una instancia no llega a contarse aquí.

### Turnos rechazados

Un 422 no crea turno, así que se guarda sin `ordinal` y con `provider_turn`. No se deduce el ordinal porque el contador se repite y el fallo acabaría en el turno anterior. Un turno obsoleto sí conserva su ordinal. La IA registra ambos con `record_ai_events`, etapa `admission`, aunque la sesión ya esté cerrada.

| Código | Motivo |
| --- | --- |
| 404 `vita_observability_disabled` | Interruptor apagado |
| 404 `voice_session_not_found` | Sesión inexistente, ajena o vencida, sin distinguir cuál |
| 422 `vita_voice_events_invalid` | Sobre del lote inválido |
| 503 `vita_voice_events_unavailable` | La base de datos no respondió en un segundo |

Quien llama ignora los fallos: perder un evento nunca afecta al paciente.

## Etapas de la propia IA

`app/observability/voice_capture.py` las apunta en memoria durante el turno y las escribe después, en otra tarea. Admite 100 escrituras pendientes por instancia; lo que no cabe o falla se cuenta como `capture/lost`.

| Etapa | Cuándo | Código |
| --- | --- | --- |
| `admission` | Tras la admisión, o al rechazar la petición (422, 403, 409, 429, 503) | Decisión o motivo del rechazo |
| `ui_return` | Al rechazar el resultado de `vita_ui` | Comprobación que falló; `reason` lleva el diagnóstico de la firma |
| `pilot_context` | Si la API falla al leer el piloto | `unavailable`; `reason` dice si respondió con error o no respondió |
| `step` | Al enviar un paso al teléfono | `screen` si actúa, `screen_look` si solo mira, `published` si publica el plan o una tarjeta |
| `lookup` | Al cerrar, una vez por clase de herramienta | `knowledge`, `personal_read`, `capture` u `other`. Nunca el nombre: diría qué dato de salud se consultó |
| `route` | Al cerrar | Motivo de la ruta (`general`, `capability`…); `reason` dice si había piloto |
| `first_token` | Al hablar por primera vez | `spoken` |
| `answer` | Al cerrar el turno | Estado de la traza; `reason` lleva el código de error |

Los tiempos cuentan desde que la petición entró en la IA. Los bloqueos clínicos se guardan todos como `clinical_guard`, porque el tema ya es un dato de salud. Una petición sin credencial de servicio (401) no deja registro. `VITA_RELEASE` identifica la versión.

### Órdenes resueltas solo con voz

Un turno que termina bien sin `step/screen` ni `step/published` se resolvió solo hablando. No es un fallo por sí mismo: una pregunta se contesta así. Es **sospechoso** si además tiene `route/general` con piloto y `lookup/knowledge`, porque pudo ser una orden que Vita no reconoció. La ruta general prepara `retrieve_knowledge` casi siempre, así que la marca señala turnos por revisar, no errores confirmados.

Pendiente: el acuse, el plan y el turno que queda obsoleto durante la planificación.

## Configuración

- `VITA_OBSERVABILITY_ENABLED` (`false`): activa la ingesta. La purga corre siempre.
- `VITA_QA_USER_IDS` (vacío): cuentas cuyas sesiones se marcan como prueba.
