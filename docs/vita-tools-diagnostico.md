# Vita y Motor 365

Diagnóstico estático de origin/dev, referencias previas al cambio. La cuenta de prueba y el despliegue no se verificaron. La expiración de la prescripción proviene del reporte.

| Entrada | Ruta y evidencia | Consecuencia |
|---|---|---|
| get_patient_data | app/tools/patient_context.py:34 → InternalAgentsController.cs:41 → Features/Agents/GetPatientAiContextQuery.cs:46 | ReadForPatientAsync y rotación de menú de siete días. No consultaba el motor. |
| get_my_nutrition | app/tools/vita.py:190 → app/vita/client.py:105 → InternalVitaController.cs:26 → Features/Agents/Vita/GetVitaContextQuery.cs:46–66 | Prescripción o estado del workflow, incluso si el motor tenía menú. |
| get_my_nutrition_plan | app/tools/vita.py:274 → InternalVitaController.cs:65 → VitaExtendedRead.cs:62–82 | GetCurrentPublishedAsync y Compose. app/vita/client.py:192 interpretaba plan nulo como falta de plan. |
| get_my_day y get_my_exercise | app/tools/vita.py:179,205 → context → GetVitaContextQuery.cs:115–145 | Exigía inscripción y semana activa de GetSnapshotAsync. Exercise exigía ExerciseRoutineId del programa anterior. |
| get_my_progress | app/tools/vita.py:210 → context → GetVitaContextQuery.cs:84–113 | Dispositivo y XP de la inscripción anterior. |
| retrieve_knowledge | app/tools/retrieval.py:59 | Búsqueda documental, no determina el día efectivo. |
| get_my_next_step | InternalVitaController.cs:25 → GetVitaNextStepQuery, MotorDayCheckinReader.cs:14 | Ya comprueba identidad y calendario para el check-in. |

La app usa Motor365PlanController.cs:29–48 y ProtocolRewardsController.cs:16. En .NET VitaMotorReader obtiene el sujeto por paciente activo, valida usuario, consentimiento y puerta del plan, lee sin seguimiento y reutiliza Calculate, ProjectCalendarDay, la decisión efectiva, Overview y ReadAsync de recompensas. La semana es una vista de ejercicio. El resumen conserva una opción por comida y puede omitir comidas por el límite de 8 KB. Una persona sin Motor conserva la ruta anterior. Los históricos fechados siguen siendo del programa anterior. En Python se amplió el contrato nutricional, la selección por plurales y las descripciones.

## Verificación y entrega

Ejecutar dotnet test tests/CoppAddresd.UnitTests --filter 'FullyQualifiedName~Features.Agents|FullyQualifiedName~Motor365' y python -m pytest tests/test_vita_contract.py tests/test_vita_routing.py tests/test_vita_extended_reads.py tests/test_patient_tool.py. En entorno autorizado comparar GET people/me/plan?includeMenu=true&includeSync=true&historyDays=7 y protocol-rewards con los cuatro contextos del mismo usuario. Revisar gramos, códigos, minutos, motivos, fechas y saldo. Comprobar bloqueo y consentimiento revocado. Probar chat y voz con «¿Cuáles son mis rutinas?» y «¿Qué opciones tengo para cenar?».

Publicación pendiente de decisión del responsable. Actualizar primero el lector Python compatible con la respuesta anterior, después la API y verificar las dos rutas. Sin migración de datos.
