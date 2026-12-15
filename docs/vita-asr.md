# Prueba aislada de reconocimiento de voz

La configuración usa el [contrato del agente](https://elevenlabs.io/docs/eleven-agents/api-reference/agents/update)
y los [ajustes de conversación](https://elevenlabs.io/docs/eleven-agents/customization/conversation-flow).
El objetivo es comparar pausas en español y órdenes interrumpidas con la versión fijada.

1. Proporcionar ELEVENLABS_API_KEY y VITA_ELEVENLABS_VERSION_ID solo en el entorno del proceso.
2. Ejecutar `uv run python -m scripts.provision_vita_asr`. El resultado `pending` indica
   que la rama de prueba no existe. No se escribe nada.
3. Tras autorización, `--apply` permite crear únicamente la rama vita-ui-asr-es-v1
   desde la versión fijada de vita-ui-v1. La segunda ejecución comprueba la configuración.
   Si la versión cambió, detenerse y revisar la nueva base. No se cambia el tráfico.
4. Una vez publicado y aceptado el consentimiento, verificar dos idiomas, pausas entre
   cantidad y unidad, interrupción durante el saludo y el vuelo, y cancelación antes de
   guardar. Comparar tiempo hasta primer audio, tiempo hasta primer gesto y errores.
   El modo patient puede aumentar el tiempo de espera. La elección requiere medición real.

El vocabulario compartido solo contiene nombres de producto y términos genéricos.
No cargar medicación, datos de la cuenta ni historiales en una rama compartida.
La prueba no altera la retención, el agente principal ni la variable de despliegue.
