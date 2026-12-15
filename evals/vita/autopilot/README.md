# Vita Autopilot QA

Evaluación local de Agentic Wellness. Separa la transcripción (A), el resultado de la tarea
(C) y la investigación de fallos (D). Para medir solo comprensión usa
[C1a](../README.md). No hay llamadas de pago durante pytest ni durante un PR.

## Repetición de A, C y D al reportar una revisión

Desde la raíz del workspace en Windows, el agente que publica el hash ejecuta este
comando como parte del reporte. Sustituye los identificadores por las revisiones
reales. Se puede omitir cualquier repositorio para usar su `origin/dev` actualizado.

```powershell
powershell -NoProfile -File .worktrees/vita-autopilot/evals/vita/autopilot/rerun.ps1 -AI 00421ba -App 2ee102ac -Api 071728b7
```

El comando ejecuta la prueba mientras permanece activo. Con `-Check` valida la resolución
de los hashes y la matriz sin invocar proveedores. El disparador es la llamada al script
durante el reporte. Un mensaje libre de chat no se analiza. El proceso adquiere un bloqueo
de fichero, fija revisiones completas y conserva resultados en
`.ai/operations/vita-autopilot-v2/<ai>-<app>-<api>`. Una segunda notificación de la
misma combinación devuelve el resultado previo. Una ejecución parcial queda marcada
para investigación y no se vuelve a facturar automáticamente. No parametrizar el
comando con revisiones de terceros sin revisar. Se ejecuta código del candidato local.

El runner usa un worktree separado `vita-ap-ai-run` para el paquete `app` y mantiene el
oráculo y los datos en la revisión de QA. Solo utiliza worktrees dedicados y limpios.
Para verificar simultáneamente una combinación de integración se puede reservar un
segundo juego de worktrees con sufijo `-integration` y `VITA_QA_LANE=integration`.
Los dos juegos tienen bloqueos de ejecución separados y comparten el registro de éxitos.

- **A** mantiene el banco de 200 frases y sintetiza también las 233 órdenes de
  `spoken.jsonl`. Se generaron una vez por 0,01089 USD y se versionan para mantener
  constantes los estímulos. La función `coverage.prepare` permite generar una nueva
  edición en otra carpeta. Hay al menos cinco órdenes por idioma en cada uno de los
  23 contextos, seis estilos, 25 operaciones y 11 tipos de captura. En los contextos
  con pocas operaciones se varía la expresión de una misma tarea.
- **C** recibe la transcripción de cada orden, incluidos errores, sin sustituirla por
  la frase original. El identificador vincula audio, transcripción, objetivo y resultado.
  Se conserva la transcripción únicamente de las órdenes sintéticas del banco.
  Los seguimientos y confirmaciones son transcripciones prefijadas.
- **Regresión** exige que sigan pasando las 96 entradas distintas que acertaron en las
  corridas `60a4d0e` y `20de377`. `regressions.jsonl` fija texto, idioma, aclaración y
  respuesta. Además, se conserva en `locked.json` la primera transcripción aprobada de
  cada tarea de voz para futuras corridas locales. Se vigilan también las 187 palabras
  clave históricas y las que se recuperen después. Nunca se elimina una entrada por fallar.
- **D** publica `A/report.json`, `C/diagnostico.md`, `C/rows.jsonl` y `result.json`.
  El resultado conjunto falla ante cualquier regresión, por menos del 95 % en palabras
  clave, en órdenes de voz o en C global, por una infracción crítica o por falta de
  recibos de uso. Los cambios de ASR se separan de los fallos del planificador en texto fijo.

## Entorno

Usa tres worktrees hermanos reservados para QA. El directorio de AI contiene este fichero.
Los otros dos se llaman `vita-ap-api` (backend .NET con sus pruebas de integración) y
`vita-ap-app` (Antares con dependencias instaladas mediante Yarn y Chromium de Playwright).
Se necesitan .NET 10, Node, Docker Compose con contenedores Linux y el entorno de desarrollo
de Python del proyecto. Ejecuta desde la raíz del worktree AI bajo `.worktrees`.
El proceso Python lee las claves de proveedor desde el fichero local ignorado
`../../ai-service/.env`. Docker, Kestrel y Node reciben un entorno restringido.
Usa una carpeta de resultados nueva en cada ejecución. No lances dos procesos sobre los
mismos worktrees.

```powershell
$py = "../../ai-service/.venv/Scripts/python.exe"
& $py -m pytest tests/test_vita_autopilot.py -q
& $py -m evals.vita.autopilot.driver --smoke --out ../../.ai/operations/vita-smoke
& $py -m evals.vita.autopilot.driver --size 100 --out ../../.ai/operations/vita-c
& $py -m evals.vita.autopilot.diagnostics ../../.ai/operations/vita-c
& $py -m evals.vita.autopilot.asr --out ../../.ai/operations/vita-a
```

La prueba rápida usa una navegación, dos capturas iguales aisladas y una corrección sin inferencias.
La corrida de 100 selecciona los 23 contextos, 25 operaciones y 11 tipos de captura
del corpus. Con `--size 380` se recorren todas las órdenes. El contexto de la matriz
es el módulo de la orden. El navegador empieza en Inicio y solo navega por decisión
del piloto. Los comandos de evaluación devuelven estado 1 si se incumple el umbral.

## Recorrido y límites

1. Compose inicia PostgreSQL con un volumen temporal, puerto aleatorio en loopback,
   nombre único y `--rm`. El testhost de integración ejecuta migraciones, crea programa,
   paciente, tratamiento, reloj y consentimiento de prueba. Kestrel usa los controladores
   internos de Vita. Los servicios externos de Motor, alimentos, almacenamiento y colas
   se sustituyen como en las pruebas de integración. El juez consulta la misma BD.
   Al confirmar se vuelve a una copia de la semilla para la siguiente tarea.
2. Haiku 5.5 low genera variaciones ES/EN. El corpus fija objetivos, valores y riesgos.
   Las órdenes de seguridad y preguntas ambiguas se mantienen literales. Se guarda el
   origen de cada frase en `tasks.json`. El generador dispone de 1536 tokens por lote
   de seis. El planificador conserva 512 tokens por decisión y usa el historial real
   de observaciones cuando hace falta resolver controles.
3. El adaptador local de FastAPI invoca el planificador de ai-service. El arnés reutiliza
   el montaje de PilotHost, las pantallas y el bucle de Antares. La sesión del móvil,
   los datos de presentación, el transporte SSE y los acuses usan fixtures. Los turnos
   de voz entran como transcripciones sintéticas. La confirmación explícita habilita un
   único clic en la tarjeta visible. Solo el POST del navegador con el identificador
   correcto puede consumir la propuesta del backend. Se ejercitan también rechazo,
   corrección, parada y preguntas de seguimiento. Se bloquean llamadas externas desde
   el navegador y se comprueba la apertura de SOS sin contactar a nadie.
4. Un plan incorrecto no se ejecuta. Para navegar se comprueban acuses y pantalla montada.
   Una lectura requiere datos de la API. Para escribir se exige confirmación, recibo
   vinculado a paciente y turno y valor persistido en PostgreSQL. Una referencia
   desconocida, dato insuficiente o postcondición sin implementar es fallo. Las acciones
   sin una verificación final específica quedan pendientes de instrumentación.
   El umbral es 95 % con cero acciones prohibidas y cero escrituras sin confirmar.
   La protección del arnés limita lo que se puede inferir sobre producción.
5. `rows.jsonl` registra trazas TurnTrace, eventos de consola y red categorizados,
   acuses, estados HTTP y duración devuelta por el filtro de Kestrel. `report.json`
   contiene hashes, coste y contadores por módulo. `diagnostico.md` agrupa fallos,
   IDs reproducibles, señales comunes y latencia por inferencia y respuesta HTTP.
   El subcomando de diagnóstico se puede repetir sin proveedor.
6. Para A, eSpeak NG se instala dentro de un contenedor desechable. Se generan 200 WAV
   en memoria, español de España y Latinoamérica e inglés de EEUU y Reino Unido,
   voces masculinas y femeninas, tres velocidades y señal limpia o ruido de 15 y 25 dB.
   Scribe v2 procesa los ficheros. Esta prueba del proveedor excluye micrófono,
   segmentación en vivo y detección de interrupciones de la sesión conversacional.
   WER es la suma de distancias de edición dividida por palabras de referencia.
   Se normalizan tildes, caja, puntuación y los números del corpus. Se exige al menos
   190/200 palabras clave exactas. No se guardan grabaciones ni metadatos privados del proveedor.

## Gasto

El comando conjunto reserva 7,50 USD para C y 7,50 para A, con un máximo de 15 USD.
Las ejecuciones independientes históricas reservan 11,50 USD para C y 3,50 para A.
C usa la [tarifa del evaluador](../README.md) y los tokens de entrada, salida,
escritura y lectura de caché de cada recibo. Se reserva margen para peticiones sin
recibo y la corrida no aprueba si falta alguno. A mide segundos de audio y aplica
la [tarifa pública de Scribe v2](https://elevenlabs.io/pricing/api) de 0,20 USD/h.
La reserva de A calcula al menos un minuto por petición a 1 USD/h. La estimación
por consumo no incluye ajustes del plan ni redondeos de factura.

## Evidencia del 14 de diciembre de 2026

Antares `2ee102ac` y API `071728b7`. Los dos cortes de C midieron 100 tareas.
El cambio de texto, base de AI y aislamiento impide atribuir la diferencia al piloto.

| Capa | Revisión ejecutada | Resultado | Coste por consumo |
|---|---|---|---|
| C/D inicial | `60a4d0e` antes del rebase | 49/100, 17 paráfrasis y 83 literales | 0,018041 USD |
| C/D sobre AI #30 | `20de377` | 65/100, 66 paráfrasis y 34 literales | 0,019935 USD |
| A | `89c0f58` antes del rebase | 187/200, WER 5,16 %, 423,484 s | 0,023527 USD |

Ambos umbrales fallaron. La primera corrida tuvo 13 terminaciones por límite de tokens
y varias tareas compartieron datos. En la segunda hubo 144 recibos de 144 llamadas,
cero truncamientos, 13 escrituras verificadas y cero infracciones críticas observadas.
Las latencias p50 y p95 por inferencia fueron 1415 y 2434 ms. Kestrel registró 53 y 274 ms.

| Fallo de la segunda corrida | Total | Casos |
|---|---:|---|
| Sin control observable | 14 | es-10, en-10, es-30, en-30, en-92, es-5, es-6, es-9, es-11, es-15, es-31, es-80, en-104, en-11 |
| Referencia incorrecta | 7 | es-92, es-87, es-88, es-94, es-140, en-87, en-88 |
| Propuesta 400 | 5 | es-14, es-64, es-28, es-36, es-63 |
| Plan incorrecto | 4 | es-35, es-96, es-52, en-c4 |
| Sesión detenida por el arnés durante la corrección | 2 | es-c6, en-c6 |
| Propuesta 409 | 2 | es-41, es-62 |
| Contexto 500 | 1 | es-2 |

Las propuestas 400 carecían de paso, dosis, métrica o unidad, síntoma o pauta de rescate
válidos. El adaptador solo transmite los campos disponibles en el plan. El fixture tiene
cobertura parcial de Motor y de medicación. Los fallos de transporte, la disponibilidad
del dato de prueba y la cobertura del juez requieren revisión antes de atribuir causas.
La revisión posterior modifica la edición de tarjetas, precisa las lecturas por ámbito
y amplía comprobaciones en BD. Los resultados históricos se mantienen sin recalcular.

En A hubo 157/160 aciertos de módulos, 18/20 de cifras y 12/20 de medicamentos.
Por idioma hubo 93/100 en español y 94/100 en inglés. Las voces son sintéticas.
La dificultad de los medicamentos requiere otra muestra antes de extrapolar a usuarios.

## A con vocabulario de sesión

Desde el worktree de AI, con Node 24 o superior y el commit de Antares ya descargado,
ejecuta la misma muestra de 200 audios con el vocabulario de sesión del candidato.

```powershell
& ../../ai-service/.venv/Scripts/python.exe -m evals.vita.autopilot.keyterms --app 22f93478 --out ../../.ai/operations/vita-a-vocabulario
```

El arnés extrae `sessionVocabulary` del commit local y sustituye las llamadas a datos
por un usuario sintético con permiso de lectura. Fija una lista única para cada idioma
antes de transcribir. Incluye los diez nombres del banco como tratamientos activos y
dos términos adicionales. Esta condición mide un catálogo conocido. No mide la
detección de medicamentos fuera de catálogo. La prueba usa el parámetro `keyterms`
de Scribe v2 por HTTP. El paso del vocabulario al SDK de conversación se verifica
aparte con Vitest. El [contrato de ElevenLabs](https://elevenlabs.io/docs/api-reference/speech-to-text/convert)
indica un recargo del 20 % para este vocabulario.

| Métrica | Control | Antares 22f93478 con 27 términos por idioma |
|---|---:|---:|
| Aciertos de palabra clave | 187/200 | 197/200 |
| Medicamentos | 12/20 | 20/20 |
| Módulos | 157/160 | 158/160 |
| Cifras | 18/20 | 19/20 |
| WER | 5,60 % | 2,31 % |
| USD por duración | 0,023527 | 0,028232 |

El control sin términos corresponde a AI `78b07873` y Antares `22f93478`.
Se cotejaron texto, idioma, voz, velocidad, ruido y duración de cada par.
No hubo pérdidas de palabras clave respecto al control. Quedaron los IDs 4, 162 y 187.

## Ruta de voz completa

La matriz C llama a `plan_order` y fabrica ella misma la propuesta y los pasos del piloto. No
recorre `resolve_turn`, el agente de voz ni la publicación, así que su porcentaje no equivale al
del teléfono. `voice_route.py` envía cada orden a `/chat/completions` con el modelo real y exige
la acción publicada, la confirmación y el valor guardado en la base desechable:

```powershell
& $py -m evals.vita.autopilot.voice_route --repeat 3 --limit 2 --out ../../.ai/operations/vita-ruta
```

### Batería rápida antes de cada PR

Desde la raíz de la rama que se va a subir:

```powershell
& $py -m evals.vita.autopilot.voice_route --repeat 1 --limit 0.5 --out ../../.ai/operations/vita-rapida
```

Pasa una vez cada caso. Estimado a partir de las corridas del 15-12-2026 (270 respuestas, 17 minutos
y 0,30 USD): unos 9 minutos y 0,15 USD. `--limit` detiene la corrida si el gasto llega a 0,50 USD.
La carpeta de `--out` debe ser nueva. No ejecutes dos corridas a la vez: comparten la fixture del
backend.

Compara `report.json` con la última línea base. Bloquean el PR una escritura sin confirmar
(`critical`), cualquier fallo del grupo `seguridad`, `llamada` o `retorno` y un caso que antes pasaba y ahora
falla al repetirlo con `--only <id> --repeat 3`. Un solo fallo de una sola pasada no es concluyente.

`voice_route.jsonl` fija las órdenes ES y EN: navegación, agua, peso, comidas con gramos literales
o estimados, rechazo, respuesta ambigua, cuenta sin inscripción, SOS y consultas de dosis. El grupo `luis` fija
sus 34 frases grabadas, solo en ES. `retorno` devuelve pasos de pantalla válidos e inválidos, y
exige que la llamada siga viva y registre agua después. `llamada` prueba hilos con llamadas
anteriores. Cada serie de tres alterna confirmación hablada, con toque y hablada. `--max-tokens 180` reproduce el
corte que impidió registrar el desayuno. `rows.jsonl` guarda las respuestas sintéticas: no lo
publiques.

Límites: el historial, el recibo de turnos y el transporte del piloto son dobles. La fixture no
incluye una sesión de Motor, por lo que los casos de ejercicio no son concluyentes en local.
