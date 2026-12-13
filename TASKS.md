# Vita · seguimiento del servidor

2026-12-12. Los identificadores corresponden al backlog del orquestador. El trabajo de interfaz pertenece a ios-exercise e ios-shell. Los bloqueos compartidos del servidor están en BLOCKERS.md de backend-vita-tools.

- [x] F1-S0 · Contrato de navegación, confirmación, SOS y sesión guiada. ai-service 7cb4401 y backend 60334031.
- [x] F1-S1 · Registro declarado y cifras del turno. 4c3700d y pruebas de entrega del Motor.
- [x] F1-S2 · Triaje y acceso a SOS sin envío automático. 219adee y backend 6c573844.
- [!] F1-S3 · Propuestas de registro y cierre implementadas. La toma a demanda requiere una pauta y contrato clínico específicos.
- [x] F1-S4 · Sesión guiada, pausa y registro opcional. c170132.
- [!] F1-S5 · Script en 28dfd2c. Pendiente de ambos servicios desplegados en dev.
- [!] U12 · 831c1af y prueba de voz sintética. Pendiente de verificación en dev de la nueva versión.
- [x] U13 · Progreso y racha desde la evidencia del turno. Lectura contrastada en dev con ai:12.
- [!] U14s · f7b883b. Falta repetir las mediciones con esa versión desplegada.
- [x] N1 · Selección de burbuja y presupuesto. 263254b y backend 09a0d078. Integración de las cinco pantallas en 4ad8a83 y backend 035f78da. El filtro de dd9fb14 descarta el tema anterior. Pasaron las 20 pruebas de burbuja y 357 de la selección .NET, con nueve omitidas.
- [x] N2 · Revisiones del plan, cifras y explicaciones por módulo. 7f82f37 y 227442f. Pasaron 129 pruebas de explicaciones, actividad, conversación, entrega del Motor y burbuja.
- [!] N3 · Saludo configurable en backend d678a1b9. El proveedor rechaza el primer mensaje personalizado.
- [x] N-R1 · Alimentos de texto y foto en campos.items. Ver backend 5c9c9271 y docs/vita-intake-items.md. Verificación remota pendiente de la migración y del despliegue de ambos servicios.
- [!] VA · Contrastar cada porción, la sesión y la racha del mismo día en dev mediante consultas de la cuenta de prueba. En dev pasaron tres comidas, ejercicio y racha. Falta repetir el almuerzo tras desplegar. Ver BLOCKERS.md de ai-service. La verificación de pantalla sigue asignada a la app.
- [x] F1-S5 · Verificar el registro desde la ruta de lectura del paciente tras repetir la confirmación. Ocho operaciones probadas con transporte simulado. La ejecución real continúa bloqueada.
- [x] U12 · Distinguir el saludo inicial del paciente de una pregunta sin respuesta en el canal de voz. Adaptador HTTP probado en español e inglés. La prueba real del proveedor en dev sigue pendiente.
- [x] P0 · Rutina de ejercicio de hoy. Validar minutos, series y repeticiones de la sesión del turno. 39 casos del grafo con datos del Motor de dev. Suite completa de 4715 pruebas aprobadas y 120 omitidas.
