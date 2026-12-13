# Vita · seguimiento del servidor

2026-12-12. Los identificadores corresponden al backlog del orquestador. El trabajo de interfaz pertenece a ios-exercise e ios-shell. Los bloqueos compartidos del servidor están en BLOCKERS.md de backend-vita-tools.

- [x] F1-S0 · Contrato de navegación, confirmación, SOS y sesión guiada. ai-service 7cb4401 y backend 60334031.
- [x] F1-S1 · Registro declarado y cifras del turno. 4c3700d y pruebas de entrega del Motor.
- [x] F1-S2 · Triaje y acceso a SOS sin envío automático. 219adee y backend 6c573844.
- [!] F1-S3 · Propuestas de registro y cierre implementadas. La toma a demanda requiere una pauta y contrato clínico específicos.
- [x] F1-S4 · Sesión guiada, pausa y registro opcional. c170132.
- [x] F1-S5 · Día 84, ánimo, desayuno y cierre diario verificados en dev. Ver BLOCKERS.md.
- [!] F1-S5 · La cuenta devuelve canSnooze=false. Para verificar el aplazamiento falta una cuenta de prueba habilitada con una toma pendiente.
- [x] U12 · Sesiones reales de voz en dev con audio sintético y configuración española de la app. Ver docs/vita-latencia.md. Comprobación física de la app a cargo de ios-exercise.
- [x] U13 · Progreso y racha desde la evidencia del turno. Lectura contrastada en dev con ai:12.
- [!] U14s · Mediciones antes y después en docs/vita-latencia.md. Pendiente el objetivo de latencia en conocimiento y voz.
- [x] N1 · Selección de burbuja y presupuesto. 263254b y backend 09a0d078. Integración de las cinco pantallas en 4ad8a83 y backend 035f78da. El filtro de dd9fb14 descarta el tema anterior. Pasaron las 20 pruebas de burbuja y 357 de la selección .NET, con nueve omitidas.
- [x] N2 · Revisiones del plan, cifras y explicaciones por módulo. 7f82f37 y 227442f. Pasaron 129 pruebas de explicaciones, actividad, conversación, entrega del Motor y burbuja.
- [!] N3 · Saludo configurable en backend d678a1b9. El proveedor rechaza el primer mensaje personalizado.
- [x] N-R1 · Alimentos en campos.items. En dev, la lectura del desayuno tras volver a autenticar conservó nombre, porción, calorías y macros. Ver backend 5c9c9271 y docs/vita-intake-items.md.
- [x] VA · Tras el despliegue de 35be4c8 pasaron las cuatro comidas, la sesión y la racha por API. La verificación de pantalla sigue asignada a la app.
- [x] F1-S5 · Verificar el registro desde la ruta de lectura del paciente tras repetir la confirmación. Ocho operaciones probadas con transporte simulado. La ejecución real es parcial.
- [x] U12 · Distinguir el saludo inicial del paciente de una pregunta sin respuesta en el canal de voz. Adaptador HTTP probado en español e inglés.
- [x] P0 · Rutina de ejercicio de hoy. Validar minutos, series y repeticiones de la sesión del turno. 39 casos del grafo con datos del Motor de dev. Suite completa de 4715 pruebas aprobadas y 120 omitidas.
- [x] F1-S3 · Corregir propuestas de ejercicio y paso del protocolo, acento de «pospón» y lectura de ánimo en cuentas Motor 365.
- [x] P0 · Ánimo y síntomas en perfil de cinco pasos. Correcciones de backend 785772c9 y 67fcf0ed. La prueba de lectura de ánimo distingue el recibo del protocolo del recibo anterior.
- [x] P0 · Alimentos. Coincidencia exacta de nombres de Motor en backend 52e3e10c y petición de aclaración en Vita ante VITA_CAPTURE_UNKNOWN_FOOD.
- [x] P0 · Meta de agua en a41cac9. Verificada en dev con dos consultas y navegación a Nutrición. El script --motor contrasta la cantidad y descarta propuestas de escritura.
- [x] F1-S5 · En dev con ai-service 2407c5c se verificaron las confirmaciones de síntoma, paso de signos vitales y ejercicio. Los reintentos devolvieron el mismo recibo y la lectura del paciente reflejó cada registro.
