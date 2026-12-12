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
