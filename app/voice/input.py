"""Contexto de una intervención hablada fragmentada por endpointing/tool calls."""

import re

from langchain_core.messages import AIMessage, HumanMessage

from app.safety.provider_privacy import redact_text
from app.safety.vita_delivery import protected_input_reason
from app.voice.language import latest_user_index

_PRIVATE = re.compile(
    r"\b(?:contrase[nñ]a|clave|c[oó]digo|token|pin|otp|password|passcode|secret|card|tarjeta|"
    r"verificaci[oó]n|verification|\d{4,})\b",
    re.I,
)


def recent_voice_data(messages: list, session_id: str, ordinal: int) -> str:
    """Solo fragmentos del titular en el hilo autorizado y la misma sesión de voz."""
    ids = {f"voice:{session_id}:{i}:user" for i in range(max(1, ordinal - 2), ordinal)}
    parts = []
    for message in reversed(messages):
        if not ids:
            break
        if not isinstance(message, HumanMessage) or message.id not in ids:
            continue
        ids.remove(message.id)
        text = message.content
        if isinstance(text, str) and not _PRIVATE.search(text) and not protected_input_reason(text):
            parts.insert(0, redact_text(text)[:160])
    return "\n".join(parts)


def pending_voice_order(messages: list, session_id: str, ordinal: int) -> str:
    """Solo la pareja consecutiva de titular y aclaración emitida por el servidor.

    El proveedor puede repetir el turno actual («75 kilos») tras un intento interrumpido
    que ya dejó su mensaje y sus tools en el hilo. Ese borrador no es un turno anterior.
    """
    current = f"voice:{session_id}:{ordinal}:user"
    draft = next((i for i, m in enumerate(messages) if m.id == current), len(messages))
    messages = messages[:draft]
    if ordinal < 2 or len(messages) < 2:
        return ""
    bot = messages[-1]
    # Entre ambos solo puede haber el intento de ese mismo turno, que no propuso nada.
    user = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    prefix = f"voice:{session_id}:{ordinal - 1}:"
    if (
        not isinstance(user, HumanMessage)
        or user.id != prefix + "user"
        or not isinstance(bot, AIMessage)
        or bot.id != prefix + "bot"
        or bot.additional_kwargs.get("vita_clarification") is not True
        or bot.tool_calls
        or not isinstance(user.content, str)
        or len(user.content) > 160
    ):
        return ""
    safe = recent_voice_data([user], session_id, ordinal)
    return safe if safe == user.content else ""


def compose_voice_input(messages) -> str:
    """Une fragmentos reales sin tratar una tool de idioma como respuesta hablada.

    La identidad y el ordinal siguen usando el historial original, sin borrar
    mensajes ni relajar sus hashes. Solo enriquece el input de routing/retrieval;
    el mensaje visible conserva el último fragmento original.
    """
    index = latest_user_index(messages)
    if index < 0:
        return ""
    parts = []
    for message in reversed(messages[: index + 1]):
        if (
            message.role == "assistant"
            and (message.content or "").strip()
            and not message.tool_calls
        ):
            break
        if message.role == "user" and (message.content or "").strip():
            parts.insert(0, message.content.strip())
    combined = " ".join(parts)
    # Nunca truncar el fragmento actual para hacer encajar contexto anterior.
    return combined if len(combined) <= 8000 else (messages[index].content or "")
