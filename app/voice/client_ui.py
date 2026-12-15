"""Contrato de herramienta de dispositivo para el Custom LLM de ElevenLabs."""

import asyncio
import hashlib
import hmac
import json
import logging
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import get_settings
from app.llm.factory import get_chat_model
from app.safety.provider_privacy import redact_text
from app.safety.vita_delivery import protected_input_reason
from app.vita.routing import capture_query
from app.voice.language import latest_user_index
from app.voice.order import BLOCK_CODES, RESTRICTIONS, SYSTEM, Order, validated

logger = logging.getLogger(__name__)
MAX_STEPS = 15


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal[
        "answer",
        "observe",
        "tap",
        "type",
        "clear",
        "select",
        "toggle",
        "scroll",
        "back",
        "open",
        "close",
        "swipe",
        "finish",
    ]
    ref: str | None = Field(default=None, max_length=48)
    value: str | None = Field(default=None, max_length=256)
    offset: int | None = Field(default=None, ge=0, le=4096)


def advertised(tools):
    return any(
        t.get("type") == "function"
        and isinstance(t.get("function"), dict)
        and t["function"].get("name") == "vita_ui"
        for t in tools
    )


def identity(secret, session, prefix, step, args):
    raw = json.dumps([session, prefix, step, args], sort_keys=True, separators=(",", ":")).encode()
    return "call_ui_" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()[:32]


def tool_chunk(secret, session, prefix, step, args):
    return {
        "index": 0,
        "id": identity(secret, session, prefix, step, args),
        "type": "function",
        "function": {"name": "vita_ui", "arguments": json.dumps(args, separators=(",", ":"))},
    }


def chain(messages, binding=None):
    """El texto de la herramienta se trata como datos. Nunca forma parte del mensaje del titular."""
    tail = messages[latest_user_index(messages) + 1 :]
    if not tail or len(tail) % 2 or len(tail) > 2 * (MAX_STEPS + 1):
        raise ValueError("invalid_ui_history")
    history = []
    for index in range(0, len(tail), 2):
        assistant, result = tail[index : index + 2]
        if assistant.role != "assistant" or len(assistant.tool_calls) != 1 or result.role != "tool":
            raise ValueError("invalid_ui_pair")
        call = assistant.tool_calls[0]
        fn = call.get("function")
        if (
            call.get("type") != "function"
            or not isinstance(fn, dict)
            or fn.get("name") != "vita_ui"
            or not result.tool_call_id
            or call.get("id") != result.tool_call_id
            or not isinstance(fn.get("arguments"), str)
        ):
            raise ValueError("invalid_ui_call")
        try:
            args = json.loads(fn["arguments"])
            payload = json.loads(result.content or "")
        except (ValueError, RecursionError):
            raise ValueError("invalid_ui_json") from None
        if not isinstance(args, dict) or not isinstance(payload, dict):
            raise ValueError("invalid_ui_payload")
        if binding and not hmac.compare_digest(
            identity(*binding, index // 2, args).encode(), result.tool_call_id.encode()
        ):
            raise ValueError("invalid_ui_binding")
        history.append((args, payload))
    return history


def control_view(view: dict) -> dict:
    """Proyecta semántica de interfaz. Omite identificadores, texto privado y valores."""
    controls = []
    restricted = []
    for node in view.get("nodes", []):
        if not isinstance(node, dict):
            continue
        label = node.get("name", "")
        if node.get("risk") == "blocked":
            code = node.get("capability")
            if isinstance(code, str) and code in BLOCK_CODES:
                restricted.append(code.replace("_", " "))
            elif not node.get("dataOnly") and isinstance(label, str) and label in RESTRICTIONS:
                restricted.append(label)
            continue
        if node.get("dataOnly"):
            continue
        if not isinstance(label, str) or label in ("[contenido externo]", "[restringido]"):
            continue
        controls.append(
            {
                "ref": node.get("ref"),
                "role": node.get("role"),
                "risk": node.get("risk"),
                "label": redact_text(label[:52]),
            }
        )
    result = {"controls": controls, "restricciones": restricted}
    context = view.get("contextDataOnly")
    if isinstance(context, str):
        result["contextDataOnly"] = redact_text(context[:384])
    return result


async def plan_order(text: str, screen: str, history: list) -> dict:
    """Interfaz común de voz y evaluación. Propaga errores del proveedor y del contrato."""
    view = history[-1][1].get("view", {}) if history else {}
    if (
        not isinstance(view, dict)
        or not isinstance(view.get("nodes", []), list)
        or len(json.dumps(view, ensure_ascii=False).encode()) > 3200
    ):
        raise ValueError("invalid_snapshot")
    settings = get_settings()
    model = get_chat_model(model=settings.vita_voice_model or None, temperature=None)
    prefix = SystemMessage(
        content=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]
    )
    request = HumanMessage(
        content=json.dumps(
            {
                "orden": text,
                "pantalla": screen,
                "vista_no_confiable": control_view(view),
                "gestos": [a["action"] for a, _ in history][-15:],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    async with asyncio.timeout(6):
        result = await model.with_structured_output(Order, method="json_schema").ainvoke(
            [prefix, request]
        )
    if not isinstance(result, Order):
        raise ValueError("invalid_plan")
    return validated(result, text, view)


async def choose(text, screen, history):
    """Planificador sin herramientas de escritura, con salida estructurada y refs observadas."""
    view = {}
    if history:
        result = history[-1][1]
        if result.get("status") not in ("observed", "changed") or not result.get("remaining"):
            return None
        view = result.get("view")
        if (
            not isinstance(view, dict)
            or not isinstance(view.get("nodes"), list)
            or len(json.dumps(view, ensure_ascii=False).encode()) > 3200
        ):
            return None
    elif protected_input_reason(text) or capture_query(text):
        return None
    try:
        result = await plan_order(text, screen, history)
        return result["choice"]
    except (TimeoutError, ValidationError, ValueError, KeyError):
        logger.warning("vita_ui_choice_invalid")
        return None
    except Exception as exc:
        logger.warning("vita_ui_planner_unavailable type=%s", type(exc).__name__)
        return None


def status_reply(history, english):
    status = history[-1][1].get("status")
    if status == "changed":
        return "The screen changed." if english else "La pantalla cambió."
    if status in ("blocked", "capture_required"):
        return "That step needs your review." if english else "Ese paso requiere tu revisión."
    return "I stopped. Check the screen." if english else "Me detuve. Revisa la pantalla."
