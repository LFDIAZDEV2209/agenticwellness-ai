# Vita · comprobaciones del chat

- [x] VA · 2026-12-12 · La consulta de almuerzo en dev no devolvió una opción completa en dos recorridos. En una consulta adicional sin artículo se confirmó una negativa sin alimentos. Desayuno, merienda, cena, nombre y duración de la sesión y racha coincidieron con el Motor. Se comprobó la fecha local antes y después. La causa del rechazo en dev queda sin confirmar.
- La ruta local ahora reconoce la consulta con y sin artículo y devuelve la opción con sus gramos directamente. Pasaron los 33 casos de test_motor_provider.py con VITA_TEST_LIVE_MOTOR=1, que lee el día y los premios de dev y ejecuta el grafo local con proveedor simulado. Pasaron también 411 pruebas de regresión y Ruff.
- Después de 35be4c8 se verificaron las cuatro comidas y el resto de lecturas mediante `python scripts/vita_actions_smoke.py --motor`. El modo consulta el plan y envía preguntas al chat sin proponer ni confirmar registros. Las comprobaciones de pantalla corresponden a la app. Los demás bloqueos de Fase 1 figuran en backend-vita-tools/BLOCKERS.md.

- [!] F1-S5 · 2026-12-12 · Las ramas remotas dev siguen en 404c8ee y ba24f442. Se verificó por GET el formato del snapshot del programa, los pasos y los registros de sincronización del Motor. El script contrasta los recibos con las lecturas del paciente para ocho tipos de operación. Las pruebas con transporte simulado detectan también un vaso ausente o duplicado. Falta probar las confirmaciones reales al desplegar ambas ramas en dev y habilitar la captura.


- [!] U14s · En dev el primer contenido de conocimiento tardó 6827 ms y el primer audio de contestación superó 3700 ms en dos sesiones en español. La medición del cliente no separa reconocimiento de voz, generación y síntesis. Ver docs/vita-latencia.md. El saludo personalizado N3 continúa dependiendo del permiso del agente de voz.
