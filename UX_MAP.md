# Vita en Protocolo, Nutrición y Ejercicio

Modo C. El Motor 365 y el chat existen. Falta persistir el desglose de comidas manuales y transitorias. Este mapa describe el servicio que consumen las pantallas de iOS.

## 1. Datos, permisos y estados

- [backend] El día local del paciente contiene número de día, racha, menú, ejercicio opcional y motivos bilingües en `why[]`. El Motor decide el plan. Una sesión nula no demuestra descanso ni permite inventar una rutina.
- [backend] El chat usa la identidad autenticada y el consentimiento vigente. La herramienta del turno debe devolver estado `ok` y fuente Motor365. Un plan antiguo de 30 días no sustituye el menú actual.
- [backend] Una propuesta pasa de pendiente a confirmada, descartada o vencida. Solo una confirmación explícita genera un recibo. La burbuja requiere consentimiento proactivo, hora habilitada y presupuesto disponible. La llamada requiere permiso de voz.
- [backend] El identificador de análisis identifica una foto procesada. El registro de comida puede existir sin ese identificador. El menú previsto no demuestra qué comió el paciente.

## 2. Trabajos del paciente

[inferido] Primero saber qué sigue y entender un cambio de intensidad o menú. Después registrar lo realizado y comprobar el resultado. Al final del día revisar el resumen antes de confirmar el cierre.

## 3. Recorridos

```mermaid
flowchart TD
  A["Módulo · GET people/me/plan"] --> B{"¿Hay cambio que explicar?"}
  B -->|Sí| C["Preguntar a Vita · POST chat/stream"]
  C --> D{"get_my_day del turno"}
  D -->|Motivo pertinente| E["Mostrar el motivo en el idioma del paciente"]
  D -->|Sin detalles| F["Decir qué falta y ofrecer revisar el plan"]
  D -->|Error| G["Reintentar en el mismo módulo"]
  B -->|No| H["Acción del módulo"]
  E --> H
  H --> I["Registro por chat · POST chat"]
  I --> J{"Revisar propuesta"}
  J -->|Confirmar| K["POST vita/me/capture/confirm"]
  K -->|Recibo| L["Volver a leer el día"]
  K -->|Venció| M["Solicitar propuesta actual"]
  J -->|Cancelar| H
```

[propuesto] Una pulsación para hablar desde la pantalla y otra para confirmar si procede. La explicación nunca inicia una escritura.

## 4. Diagnóstico

[backend] La lectura nutricional se limita a alimentos y metas. La explicación del ajuste debe usar la lectura del día, que sí contiene los motivos. Una misma jornada puede aportar razones distintas para cena y actividad. Evitar atribuir una a la otra.

## 5. Contrato de pantallas

| Entrada | Acción principal | Resultado esperado | Alternativa |
|---|---|---|---|
| [frontend] Protocolo | Consultar el siguiente paso | Pendiente real o cierre ya registrado | Abrir el día |
| [frontend] Nutrición | Explicar el menú | Motivo de alimentación de hoy | Mostrar el menú sin suponer la causa |
| [frontend] Ejercicio | Explicar la sesión | Ajuste o pausa según el Motor | Revisar el detalle sin iniciar ejercicio |
| [propuesto] Historial | Revisar una comida | Elementos confirmados o análisis identificado por separado | Conservar los totales disponibles |

## 6. Estados para verificar

[propuesto] Durante la carga conservar la pantalla. Sin conexión ofrecer reintento manual, sin burbuja automática. Si faltan motivos explicar el límite. En un día 1 sin racha evitar comparaciones. Para día 40 y racha alta usar solo datos del turno. En un día sin ejercicio respetar la pausa. Una prescripción vencida no oculta el menú del Motor. Si falta la traducción solicitada omitir el detalle no traducido.

## 7. Contrato pendiente

[propuesto] El desglose de comidas se especifica en el backend en `docs/vita-intake-items.md`. Hasta contar con persistencia, distinguir análisis, propuesta y registro confirmado.
