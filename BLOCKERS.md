# Vita · comprobaciones del chat

- [x] VA · 2026-12-12 · La consulta de almuerzo en dev no devolvió una opción completa en dos recorridos. En una consulta adicional sin artículo se confirmó una negativa sin alimentos. Desayuno, merienda, cena, nombre y duración de la sesión y racha coincidieron con el Motor. Se comprobó la fecha local antes y después. La causa del rechazo en dev queda sin confirmar.
- La ruta local ahora reconoce la consulta con y sin artículo y devuelve la opción con sus gramos directamente. Pasaron los 33 casos de test_motor_provider.py con VITA_TEST_LIVE_MOTOR=1, que lee el día y los premios de dev y ejecuta el grafo local con proveedor simulado. Pasaron también 411 pruebas de regresión y Ruff.
- Después de 35be4c8 se verificaron las cuatro comidas y el resto de lecturas mediante `python scripts/vita_actions_smoke.py --motor`. El modo consulta el plan y envía preguntas al chat sin proponer ni confirmar registros. Las comprobaciones de pantalla corresponden a la app. Los demás bloqueos de Fase 1 figuran en backend-vita-tools/BLOCKERS.md.

- [x] F1-S5 · El 13 de diciembre en dev, con ai-service b67fd67 y backend d4ecc3ee, GET /program/me/snapshot devolvió 200 en el día 84. Se verificaron ánimo y paso emocional, desayuno con alimento, porción y nutrientes, y cierre del día. La propuesta de cierre no creó registros. Cada confirmación repetida devolvió el mismo recibo. Otra sesión autenticada verificó el ánimo, la ingesta y un único cierre con fecha, adherencia y ejercicio coincidentes. No repetir estas escrituras.
- [!] F1-S5 · La cuenta devuelve canSnooze=false. Para verificar el aplazamiento falta una cuenta de prueba habilitada con una toma pendiente.

- [!] U14s · El nodo answer de conocimiento tardó 5363 ms y tools tardó 610 ms en dev. Se necesitan tiempos de generación y validación por separado. El objetivo de 1000 ms de audio tras la pregunta sigue pendiente. Ver docs/vita-latencia.md.
