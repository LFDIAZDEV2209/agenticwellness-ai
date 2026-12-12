# Catálogo de Vita

Prefijo /api/v1/internal/vita/. Lecturas por GET con identidad de sesión, nunca elegida por el modelo. Riesgo de privacidad en todas las lecturas. Un campo ausente no prueba descanso, cumplimiento ni ausencia de enfermedad.

| Herramienta | Entrada → salida | Ruta | Riesgo y disponibilidad |
|---|---|---|---|
| get_patient_data | sesión → resumen y Motor compacto | ../agents/patient-context | Clínico, disponible |
| get_my_day | sin argumentos → día, metas, menú resumido, semana de ejercicio | context?scope=day | Lectura, disponible |
| get_my_nutrition | sin argumentos → opciones por comida, gramos y macros | context?scope=nutrition | No implica consumo |
| get_my_nutrition_plan | fecha local opcional → menú vigente, historial y recomendaciones | nutrition | El histórico no proyecta días futuros |
| get_my_exercise | sin argumentos → sesión, guía por código, motivos y semana | context?scope=exercise | Solo técnica publicada |
| get_my_progress | sin argumentos → medidas, registros recientes y recompensas | context?scope=progress | Distinguir racha y saldo |
| get_my_next_step, get_my_assessments, get_my_podcast | sin argumentos → pendiente, asignaciones o contenido | context con next_step, assessments o podcast | No completa tareas |
| get_my_profile, get_my_vitals, get_my_medications | sesión, intervalo opcional para vitales → ficha, series o tomas | profile, vitals, medications | Datos sensibles |
| get_my_assessment_results, list_my_documents, read_my_document | sesión, página o id → resultados, lista o contenido | assessments, documents, documents/{id} | Restringir al titular |
| record_meal, record_checkin, record_measurement, record_medication_dose | comida, ánimo, valor o toma → propuesta y recibo | POST capture/propose y capture/confirm | Escritura existente con confirmación explícita. Ánimo no cierra Motor |
| navigate | destino, fecha y versión → abrir nutrición, ejercicio o programa | actions de context | Validar versión, sin URL libre. Pendiente validar sección de protocolo |
| record_water, record_symptom | volumen o síntoma → propuesta | sin contrato verificado | Propuesta futura, datos clínicos |
| record_motor_checkin, complete_exercise | día y cambios → propuesta | pendiente adaptador de logs/{day} | Evitar sobrescribir registros parciales |
| swap_meal | día, comida, opción publicada → propuesta | pendiente contrato de selección | Revalidar disponibilidad y versión |

Las últimas tres filas están deshabilitadas. Requieren propuesta con identidad y versión, resumen visible, confirmación explícita independiente del modelo, caducidad e idempotencia. Cancelar o dejar vencer no debe escribir.

## Comunicar el plan sin decidir sus cifras

KAN-164 permite citar la energía, los gramos de cada macronutriente o ingrediente y la duración o las series de ejercicio que devolvió el Motor 365 en el turno actual. El control usa el nombre de la herramienta y el identificador de la llamada. Exige una respuesta correcta y la fuente Motor365 en las lecturas de contexto. En el resumen del paciente y la lectura nutricional ampliada solo consulta el objeto `motor365`. La reproducción de voz se comprueba contra el turno que produjo el audio.

Cada cantidad se compara sin redondear, en su unidad. Para los gramos, Vita debe colocar el nombre del alimento o del nutriente junto a la cantidad. Una porción de 175 g de yogur no autoriza 175 g de proteína. Las notas, el historial, los documentos y las cifras introducidas en la pregunta carecen de autoridad para definir el plan. Una cantidad sin respaldo o una indicación de cambio bloquea la respuesta completa. Se mantienen las reglas clínicas y de emergencias.
