# Agentic Wellness · diagnóstico de voz

La migración aba01c5ed918 crea ai.vita_evidence. Aplicar antes del despliegue y limitar SELECT al proceso de Vita y al operador autorizado. Los registros de turnos vencen a las 2160 horas. El proceso de FastAPI purga vencidos al arrancar y cada cinco minutos. El exportador excluye vencidos aunque la purga esté pendiente.

El identificador del usuario usa HMAC con separación de dominios. AES-GCM utiliza una subclave derivada del secreto de contexto del servicio y un nonce aleatorio por registro. Su rotación sin conservar la clave anterior impide leer registros previos. Conservar el acceso al secreto restringido. Las trazas no sustituyen los recibos del dominio. La latencia corresponde al tramo del Custom LLM, no al audio o montaje móvil.

En un entorno autorizado con configuración del servicio, inyectar VITA_EXPORT_KEY aleatoria de al menos 32 caracteres desde el gestor de secretos. Ejecutar `uv run python -m scripts.export_vita_failures RUTA_PRIVADA.vita` fuera del repositorio. Se incluyen hasta 1000 turnos con corrección, error o gesto fallido en orden reciente. Para análisis en memoria usar `app.voice.evidence.decrypt(key, "export", "failures", blob)` y decodificar JSON. No imprimir transcripciones ni incorporar el archivo a tickets. El operador debe eliminar la copia al finalizar el análisis y respetar los vencimientos originales.

Los filtros de texto son preventivos y pueden omitir identificadores expresados de forma poco habitual. Tratar siempre los datos como sensibles. Los fallos de escritura de diagnóstico emiten solo el tipo de excepción. La sesión de voz conserva su resultado original.

La reserva para audio tiene un máximo de 720 horas desde el inicio de la sesión. Grabar requiere autorización vigente. No habilitar grabación por el mero hecho de desplegar la migración.
