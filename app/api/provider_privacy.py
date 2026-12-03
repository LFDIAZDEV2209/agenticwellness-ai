"""Controles HTTP para flujos que pueden saltar el adaptador de texto."""

from fastapi import HTTPException
from langsmith import tracing_context


async def require_private_voice() -> None:
    # El SDK móvil entrega voz cruda a ElevenLabs antes de invocar el LLM propio.
    raise HTTPException(status_code=503, detail="voice_privacy_unavailable")


class DisablePromptTracing:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        # El contexto cubre también los iteradores SSE y los callbacks del grafo.
        with tracing_context(enabled=False, client=None, parent=False):
            await self.app(scope, receive, send)
