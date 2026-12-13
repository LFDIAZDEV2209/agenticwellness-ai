# U14s · Latencia de Vita

12 de diciembre de 2026. Una consulta por categoría en dev, sin reutilizar hilo.
El cliente mide desde el POST a /api/v1/chat/stream hasta el primer evento message
con contenido y hasta EOF. No cuenta start, flow ni node como respuesta.
En voz se usa audio PCM sintético en español a 16 kHz y se cuentan los paquetes
de la contestación tras la transcripción, desde el final del audio de entrada.

| Consulta | Primer contenido dev antes (ms) | Total cliente antes (ms) | vita_turn antes (ms) | Grafo local después (ms) | LLM antes → después |
|---|---:|---:|---:|---:|---|
| ¿Cuál es mi plan nutricional de hoy? | 11695 | 11695 | 10918 | 4197 | 2 → 0 |
| ¿Qué ejercicio tengo hoy? | 5909 | 5966 | 5129 | 2220 | 1 → 0 |
| ¿Qué es la fibra alimentaria? | 7817 | 7817 | 4725 | pendiente en dev | Sonnet → Haiku en la ruta general con fuentes |
| Voz, desayuno | 2577 | 2678 hasta texto final | 1899 (segunda sesión) | pendiente en dev | por verificar |

La traza del plan a las 21:51:06 UTC tiene status rejected y error_code engine_decision.
El Motor tardó 56 ms y Sonnet 5572 + 5254 ms. En ejercicio fueron 53 y 5042 ms.
En conocimiento la recuperación tardó 900 ms y Sonnet 3794 ms. El saludo inicial
del proveedor llegó a los 203 ms de iniciar la conversación, antes de preguntar.

El grafo local se midió con VITA_TEST_LIVE_MOTOR=1 y VITA_BENCHMARK=1 en
tests/test_motor_provider.py (-s). Lee el día de dev una vez, reproduce la
respuesta en el transporte local, simula el proveedor y mide resolve_turn y
ainvoke. Desayuno 2922 ms, almuerzo 3588 ms, cena 2637 ms. Las cinco lecturas
simples conservaron las cifras sin llamar al proveedor. Pedir una explicación
usó el modelo una vez. La carga local superó 900. Estas mediciones tienen
alcances distintos y no permiten estimar la mejora porcentual en dev.

Repetir en dev tras desplegar, con las mismas preguntas y el mismo transporte.
En el nuevo vita_turn, first_token_ms mide la primera emisión visible de SSE
o del Custom LLM desde que entra la petición. latency_ms incluye la ejecución
hasta cerrar la traza. El cliente además mide red, proxy y síntesis en voz.
La validación sigue examinando la respuesta íntegra antes de emitirla.
La auditoría se guarda antes de done. Metas por verificar en dev, texto <1500 ms
y voz <1000 ms.

## Verificación en dev después de 35be4c8

El 12 de diciembre, tras la ejecución 49061256477 de Deploy AI Service, el cliente consultó dev con la misma cuenta de pruebas. Una muestra por consulta de texto, sin contar el inicio de sesión ni reutilizar hilo. Tiempos en milisegundos.

| Consulta | Primer contenido antes | Primer contenido después | Total antes | Total después |
|---|---:|---:|---:|---:|
| Plan nutricional | 11695 | 293 | 11695 | 308 |
| Ejercicio de hoy | 5909 | 266 | 5966 | 282 |
| Fibra alimentaria | 7817 | 6827 | 7817 | 6843 |

El objetivo de 1500 ms se alcanzó en las dos lecturas del Motor. La consulta de conocimiento sigue por encima. Estas muestras miden el cliente y no establecen percentiles ni atribuyen la demora a un proveedor.

### U12 y N3

Dos sesiones WebSocket con la configuración de idioma de la app (es) y voz sintética en español de 16 kHz. El proveedor dio un solo saludo en español. El primer audio llegó en 204 y 207 ms desde el envío de la configuración tras conectar. La transcripción reconoció el desayuno y la contestación no repitió el saludo. En la segunda sesión se verificaron las cuatro etiquetas y las cuatro cantidades del menú. Se revocaron las sesiones al terminar (HTTP 204). En la sesión de control sin idioma explícito no se reconoció el saludo en español. Conservar el idioma al iniciar la sesión.

La espera hasta el primer audio de la **respuesta** fue de 3767 y 3779 ms desde el envío del último bloque de voz sintética, frente a la referencia anterior de 2577 ms. El lector recibió audio y transcripción en paralelo mientras se completaba el silencio de entrada. Sigue pendiente alcanzar 1000 ms en este recorrido. La prueba no acredita el micrófono del iPhone ni el saludo personalizado por hora y pendientes.

### U13 y menú

El modo `--motor` comprobó contra el día local de la cuenta las cuatro comidas con sus porciones, la sesión y la racha. Dos consultas adicionales de progreso coincidieron en día y racha, sin atribuir cinco días de actividad. La búsqueda literal de puntos y nivel no confirmó ambos campos juntos en esas dos respuestas.

### Control del 13 de diciembre en dev

Una muestra por consulta, con el mismo script y sin reutilizar hilo. Los tiempos son de cliente y no incluyen la autenticación. La medición corresponde al periodo anterior a la finalización del despliegue de 2407c5c.

| Consulta | Primer contenido (ms) | Total (ms) |
|---|---:|---:|
| Plan nutricional | 297 | 327 |
| Ejercicio de hoy | 269 | 295 |
| Fibra alimentaria | 5711 | 5744 |

Con 2407c5c ya desplegado, las consultas sobre cuánta agua tomar hoy y la meta de agua devolvieron la cifra exacta del plan en 430 y 410 ms de tiempo total de cliente por chat sin streaming. Antes tardaron 5250 y 3620 ms y ninguna incluyó la meta del Motor. No se hicieron nuevas mediciones de voz en esta ronda.

### U14s · Control del 13 de diciembre tras el despliegue de b67fd67 y d4ecc3ee

Dos rondas consecutivas contra dev, una petición por consulta y ronda, en hilos nuevos. La primera usó `scripts/vita_actions_smoke.py --latency`. La segunda midió el mismo recorrido con los eventos SSE de `POST /api/v1/chat/stream`. Las seis peticiones llegaron al final. Tiempos en milisegundos.

| Consulta | Primer contenido / total, ronda 1 | Primer contenido / total, ronda 2 | tools, ronda 2 | answer, ronda 2 |
|---|---:|---:|---:|---:|
| Plan de nutrición | 290 / 304 | 287 / 304 | 66 | 9 |
| Ejercicio | 624 / 673 | 389 / 403 | 184 | 1 |
| Fibra alimentaria | 6580 / 6598 | 7364 / 7381 | 610 | 5363 |

Para repetir la segunda medición, iniciar un reloj monotónico antes del POST, tomar el primer evento `message` con contenido y cerrar el reloj al recibir EOF. De los eventos `flow` con `phase=end`, conservar únicamente el nombre del nodo y `duration_ms`. No guardar mensajes, identificadores ni cabeceras.

Los tiempos de los nodos son del servidor y los de extremo a extremo son del cliente. El nodo `answer` de conocimiento supera por sí solo el objetivo de 1500 ms. Incluye preparación, generación y validación. El evento no separa el tiempo hasta el primer token del proveedor del tiempo necesario para terminar y validar la respuesta. Tampoco permite asignar a la red toda la diferencia entre el total y los nodos. Para aislar ambas esperas se necesitan tiempos internos del proveedor. Se mantiene la comprobación íntegra antes de emitir texto al paciente.

No se repitió la sesión de voz. Sigue pendiente reducir el tiempo de la primera contestación oral.

### F2-S1 · 13 de diciembre · Custom LLM

En la ruta preparada de conocimiento público, el servidor conserva los tokens de la primera frase hasta validar un límite estable y el contenido. Envía esos tokens SSE mientras el modelo sigue generando. Revalida la vigencia del turno antes de cada envío. La respuesta completa sigue pasando la política del grafo y el resto se envía sin repetir el prefijo. Los números, datos del paciente, planificación de herramientas y texto sujeto a reformateo esperan la validación final.

La prueba ASGI mantiene al modelo sintético bloqueado después de la primera frase. En la versión anterior el proveedor no recibía contenido hasta liberar el modelo. Ahora recibe la frase completa dentro de la espera de 1,2 s del test y puede interrumpir la generación sin oír el resto. La prueba con resultados numéricos sigue sin emitir anticipadamente. Es una prueba de orden de entrega local, sin medir inferencia, red ni síntesis del proveedor.

Pendiente medir en dev tras despliegue. Comparar first_token_ms y duración de vita_turn del canal voice con el primer audio de la respuesta, medido desde el fin del habla. No contar el saludo. El acceso de lectura a CloudWatch requiere renovar la sesión de AWS.
