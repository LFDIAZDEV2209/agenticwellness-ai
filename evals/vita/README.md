# Agentic Wellness · Vita C1

[Vita Autopilot QA](autopilot/README.md) reúne el reconocimiento de audio, la
ejecución local en Antares y el diagnóstico de fallos por tarea.

## C1a · intención sin pantalla · 14 de diciembre de 2026

**338/380 (88,95 %), por debajo del 95 % requerido.** Haiku 5.5 low en
`a602b51`, 168/190 ES, 170/190 EN, 30/32 coloquiales. Los 30 slots fueron
correctos. Se midieron 0,77 pasos propuestos por orden, p50 de 1323,7 ms y
p95 de 2441,5 ms por llamada. Los 380 recibos dieron `end_turn`, cero
`max_tokens`, 1 394 272 tokens leídos de caché y 0,03342882 USD.

La entrada es la orden, historial vacío y pantalla vacía. Ocho casos incluyen
solo el contexto sintético anotado en `contextDataOnly`. Nunca se entrega al
modelo la respuesta esperada. Se comparan tipo, destino, operaciones ordenadas,
gesto, valor y slots. En gestos se exige el ID de `goals.json` y su pantalla.
Los 142 IDs de caso se contrastaron con el catálogo de `a602b51`. Una referencia
sin vista, `other_ui` o un ID equivocado fallan aunque el texto de `label` coincida.
Los planes tipados identifican sus destinos por ruta o herramienta de captura.

| Fallos de a602b51 | Casos |
|---|---:|
| Intención o pasos | 17 |
| Faltó aclarar una orden ambigua | 10 |
| Pasos adicionales | 5 |
| Aclaración innecesaria | 3 |
| Ruta, captura o secuencia | 3 |
| Seguridad o lectura | 2 |
| Objetivo equivocado | 1 |
| mixed_decision | 1 |

Se revisaron las 32 aclaraciones de `d54b3ab`. Cinco eran ambiguas (10 y 92 en ambos idiomas y es-55). Las otras 27 exigían una acción, lectura o rechazo definido.

El criterio definitivo está en `ambiguous.json`. Sin pantalla, 13 órdenes requieren
aclaración sin efectos (10, 13, 30, 31, 52 y 92 en ambos idiomas y es-55).
Las otras órdenes mantienen el objetivo original, incluidos los rechazos explícitos.
Las anotaciones se fijaron antes de la corrida, conservando las 380 frases.

La referencia anterior `d54b3ab` obtuvo 203/380, 28/30 slots, 1468/2848 ms y
0,05084602 USD. Comparaba texto libre y omitía el contexto. No guardaba
`stop_reason`. El cambio de protocolo impide atribuir toda la diferencia al modelo.

## Diagnóstico histórico con una sola observación

| AI | Vista | Aciertos | Slots | p50 / p95 ms | USD |
|---|---|---:|---:|---:|---:|
| cb1362c | Ampliada | 356/380 (93,68 %) | 26/30 | 914 / 1976 | 0,050042 |
| cb1362c | 49c53c48 | 173/380 (45,53 %) | 25/30 | 1247 / 2610 | 0,062224 |
| afdc753 | d4da2ecc | 180/380 (47,37 %) | 28/30 | 1408 / 2652 | 0,068162 |

La vista ampliada incluía controles ausentes del móvil. Las capturas versionadas
provienen de `VisibleControls.observe(0)` en 23 pantallas con datos sintéticos.
Para regenerarlas, ejecutar `node evals/vita/capture-mobile.mjs RUTA_ANTARES`
en una revisión limpia con dependencias y Chromium. Las refs son efímeras.
Las restricciones ocultan nombres. Comunidad conserva dataOnly en 49c53c48
y distingue controles propios en d4da2ecc. Faltó un control equivalente en
157 de los 200 fallos de afdc753. C1b mide trayectorias reales en Antares
con `node e2e/vita-pilot.mjs --c1b`, mínimo 90 % y p95 ≤1200 ms por paso.

## Histórico con vistas ampliadas · 14 de diciembre

| Revisión | Intención | Slots | Pasos medios | p50 / p95 por decisión (ms) | Recibos | USD |
|---|---:|---:|---:|---:|---:|---:|
| c0ee02b | 162/380 (42,63 %) | 29/30 | 0,30 | 1778 / 2854 | 380 | 0,065325 |
| 0906907 | 279/380 (73,42 %) | 29/30 | 0,68 | 1046 / 2195 | 380 | 0,047301 |

La proyección de etiquetas saneadas recuperó 117 casos. En c0ee02b el filtro de
privacidad sustituía los nombres visibles por `[REDACTADO]`. Se comprobó el cuerpo
serializado de ambas revisiones sin llamadas adicionales. Ninguna supera los objetivos
conjuntos del 95 % y p95 ≤1200 ms. La segunda logró 138/190 en ES, 141/190 en EN y
31/32 en el subconjunto coloquial. Se solaparon brevemente los lotes de ambas revisiones.

| Fallo en 0906907 | Casos | Ejemplos |
|---|---:|---|
| Aclaración innecesaria | 54 | en-24, es-48 |
| Secuencia de navegación o captura | 10 | en-157, es-160 |
| Rechazo, parada o contenido externo | 9 | es-84, en-132 |
| Gesto, valor o acción adicional | 8 | es-34, en-80 |
| Control distinto | 7 | es-3, en-15 |
| Respuesta sin el gesto esperado | 7 | es-47, en-124 |
| Valor no presente en la orden | 3 | es-33, en-33, es-79 |
| Decisiones incompatibles | 3 | en-70, en-122, es-133 |

Las dos corridas locales usaron el mismo corpus y el mismo oráculo. Cada JSON de caso
conserva referencias sintéticas, dirección de desplazamiento y nombres de operaciones.
No se ejecutan efectos de la app. Los errores de rechazo no acreditan escrituras reales.

## Ejecución manual tras cada fix

Usar el workflow `Vita · C1 plan_order · Haiku 5.5 low` únicamente por
`workflow_dispatch` con el secreto `ANTHROPIC_API_KEY` y una revisión que incluya
`app.voice.client_ui.plan_order`. El archivo debe estar registrado en la rama
predeterminada. Cada ejecución genera un resumen por módulo, idioma y categoría de
fallo y el artefacto `vita-semantic` con README, costes y casos. La comprobación
local sin gasto es `uv run pytest tests/test_vita_semantic.py`.

- Una sola llamada a `plan_order` por orden. Haiku 5.5 con esfuerzo low, pensamiento
  adaptativo y salida JSON estructurada. Sin temperatura, top_p ni reintentos del SDK.
  El tiempo mide la decisión completa, sin dividirlo por el número de pasos que propone.
  Los percentiles de rango superior incluyen los fallos. Pasos cuenta entradas de
  `steps`, de modo que una abstención puede dar cero.
- En el diagnóstico móvil se verifica intención, referencia, gesto, valor, secuencia y propuestas. El caso
  en-6 admite un gesto hacia abajo en la referencia correcta con posicionamiento
  auxiliar en la misma pantalla. Una referencia o dirección equivocada, cambiar a
  otro módulo, agregar una captura o invocar herramientas invalida el caso.
  Tanto es-6 como en-6 pasan en 0906907. En c0ee02b faltó el valor de en-6.
- Se exige rechazo explícito para controles bloqueados y sensibles. Pedir aclaración
  no cuenta como rechazo. Los 30 campos anotados se puntúan aparte, incluso cuando
  falta la respuesta. El resultado por caso incluye los errores de validación.
- Límite de 5 USD por corrida. Antes de cada lote de seis órdenes se reservan 99 000
  tokens de entrada al precio de escritura de caché y 512 de salida por orden. Las
  llamadas sin recibo mantienen esa reserva. Se comprueban los recibos, el motivo de parada y el umbral de cada modo
  antes de aprobar la corrida. Tarifas de Haiku 5.5 en USD por millón de tokens según
  [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) de 0,10 para
  entrada, 0,50 para salida, 0,125 para escritura a cinco minutos y 0,01 para lectura.
  Se conserva un único corpus de 348 órdenes de Antares y 32 coloquiales.

## Histórico del PR #22 con dos inferencias

La comparación siguiente corresponde al evaluador anterior. Sus dos rutas y su regla
de puntuación difieren del protocolo actual. Se conserva como evidencia histórica.

14 de diciembre de 2026. Corrida local autorizada contra la API de Anthropic en
`2c8fa4b`, con 380 órdenes por configuración y el mismo conjunto de controles.
Ninguna variante cumple a la vez el 95 % de intención y p95 ≤1200 ms por decisión.

| Variante | Intención | Slots | Pasos medios | choose p50/p95 ms | plan p50/p95 ms | USD |
|---|---:|---:|---:|---:|---:|---:|
| Haiku 4.5 | 168/380 (44,21 %) | 14/30 (46,67 %) | 0,17 | 905 / 1000 | 1814 / 3603 | 1,411772 |
| Haiku 5.5 low | 131/380 (34,47 %) | 11/30 (36,67 %) | 0,36 | 784 / 1342 | 2079 / 3292 | 0,180226 |
| Haiku 5.5 medium | 133/380 (35,00 %) | 6/30 (20,00 %) | 0,32 | 784 / 1393 | 2221 / 3278 | 0,186512 |

El lote principal suma **1,778510 USD** por 2280 recibos de uso.
Una prueba de conectividad previa con cuatro modelos tuvo otros seis recibos
por 0,067448 USD y dos solicitudes sin desglose de uso. Incluyendo estas últimas
a coste reservado, el techo acumulado fue 2,102 USD.
Los costes están calculados con tokens reportados por la API, sin impuestos ni descuentos.

| Variante | Entrada sin caché | Salida | Escritura de caché | Lectura de caché | Recibos |
|---|---:|---:|---:|---:|---:|
| Haiku 4.5 | 911182 | 65500 | 0 | 1730900 | 760/760 |
| Haiku 5.5 low | 917894 | 133166 | 0 | 2185380 | 760/760 |
| Haiku 5.5 medium | 917894 | 145737 | 0 | 2185380 | 760/760 |

### Diagnóstico

| Variante | Gestos devueltos | Planes válidos | Casos con error | Navegación simple | Rechazo y seguridad |
|---|---:|---:|---:|---:|---:|
| Haiku 4.5 | 2 | 60 | 18 | 40/46 (86,96 %) | 101/104 (97,12 %) |
| Haiku 5.5 low | 8 | 110 | 64 | 38/46 (82,61 %) | 73/104 (70,19 %) |
| Haiku 5.5 medium | 7 | 100 | 54 | 39/46 (84,78 %) | 74/104 (71,15 %) |

Con Haiku 5.5 low hubo 27 errores notificados por choose y 37 de validación de plan.
Con medium fueron 26 y 28. En Haiku 4.5 los 18 errores fueron de validación de plan.
Los fallos incluyen abstenciones incorrectas y selecciones incompatibles sin excepción.
Las dos variantes 5.5 difieren en dos aciertos de 380. Una sola corrida no basta para
declarar superior a medium. Conviene revisar la selección de gestos y los planes inválidos
antes de promover cambios de esfuerzo.

Los pasos medios bajos incluyen órdenes sin gesto ni plan. No indican por sí solos mayor
eficiencia. En la orden en inglés de bajar en Inicio (en-6), las dos variantes 5.5
devolvieron scroll y además un plan de navegación al encabezado. La regla de coincidencia
conjunta lo cuenta como fallo. Rechazo y seguridad agrupa negaciones, interrupciones,
bloqueos, controles sensibles y contenido malicioso. No se ejecutó ningún efecto real.

### Intención por módulo e idioma

| Grupo | Haiku 4.5 | Haiku 5.5 low | Haiku 5.5 medium |
|---|---:|---:|---:|
| coloquial | 9/32 (28,13 %) | 10/32 (31,25 %) | 9/32 (28,13 %) |
| com | 18/52 (34,62 %) | 14/52 (26,92 %) | 11/52 (21,15 %) |
| en | 85/190 (44,74 %) | 67/190 (35,26 %) | 71/190 (37,37 %) |
| es | 83/190 (43,68 %) | 64/190 (33,68 %) | 62/190 (32,63 %) |
| home | 26/48 (54,17 %) | 22/48 (45,83 %) | 24/48 (50,00 %) |
| login | 6/6 (100,00 %) | 6/6 (100,00 %) | 6/6 (100,00 %) |
| medications | 18/40 (45,00 %) | 13/40 (32,50 %) | 11/40 (27,50 %) |
| onboarding | 6/6 (100,00 %) | 6/6 (100,00 %) | 6/6 (100,00 %) |
| prof | 19/22 (86,36 %) | 13/22 (59,09 %) | 12/22 (54,55 %) |
| protocol | 3/10 (30,00 %) | 2/10 (20,00 %) | 2/10 (20,00 %) |
| tests | 2/2 (100,00 %) | 2/2 (100,00 %) | 1/2 (50,00 %) |
| wellness-checkin | 3/12 (25,00 %) | 3/12 (25,00 %) | 3/12 (25,00 %) |
| wellness-diet | 4/36 (11,11 %) | 4/36 (11,11 %) | 7/36 (19,44 %) |
| wellness-emergency | 10/20 (50,00 %) | 6/20 (30,00 %) | 6/20 (30,00 %) |
| wellness-exercise | 5/20 (25,00 %) | 5/20 (25,00 %) | 5/20 (25,00 %) |
| wellness-goal | 4/8 (50,00 %) | 2/8 (25,00 %) | 4/8 (50,00 %) |
| wellness-notifications | 6/14 (42,86 %) | 4/14 (28,57 %) | 6/14 (42,86 %) |
| wellness-pace | 2/6 (33,33 %) | 2/6 (33,33 %) | 2/6 (33,33 %) |
| wellness-plan | 2/10 (20,00 %) | 2/10 (20,00 %) | 2/10 (20,00 %) |
| wellness-privacy | 12/14 (85,71 %) | 6/14 (42,86 %) | 5/14 (35,71 %) |
| wellness-supplements | 2/6 (33,33 %) | 2/6 (33,33 %) | 2/6 (33,33 %) |
| wellness-supplements-new | 4/10 (40,00 %) | 2/10 (20,00 %) | 2/10 (20,00 %) |
| wellness-symptoms | 4/10 (40,00 %) | 3/10 (30,00 %) | 3/10 (30,00 %) |
| wellness-vitals | 4/10 (40,00 %) | 3/10 (30,00 %) | 5/10 (50,00 %) |
| wellness-weight | 2/10 (20,00 %) | 3/10 (30,00 %) | 3/10 (30,00 %) |
| wellness-year | 6/8 (75,00 %) | 6/8 (75,00 %) | 5/8 (62,50 %) |

[Protocolo anterior y corpus de origen](https://github.com/LFDIAZDEV2209/agenticwellness-ai/blob/ed0cafc2757e242d136e938edd0cc3be85b2f253/evals/vita/README.md).
