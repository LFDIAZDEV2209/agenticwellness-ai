"""Lectura incremental del plan. Solo el resultado completo puede producir acciones."""

import json
import logging
import re
from functools import lru_cache
from time import perf_counter

from anthropic import transform_schema
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import ValidationError

from app.llm.private_models import PrivateChatAnthropic
from app.voice.order import Order, Sequence

logger = logging.getLogger(__name__)
_FIRST = re.compile(r'^\s*\{\s*"steps"\s*:\s*\[\s*')


@lru_cache(maxsize=2)
def _format(schema: type[Order] | type[Sequence]) -> dict:
    """Solo dos esquemas estáticos. Ningún mensaje o dato de sesión entra en caché."""
    return {"type": "json_schema", "schema": transform_schema(schema)}


async def run_plan(
    model: BaseChatModel,
    schema: type[Order] | type[Sequence],
    messages: list[BaseMessage],
) -> Order | Sequence | dict:
    if not isinstance(model, PrivateChatAnthropic):
        return await model.with_structured_output(
            schema, method="json_schema", include_raw=True
        ).ainvoke(messages)

    start = perf_counter()
    raw = ""
    reason = None
    first_step_ms = None
    decoder = json.JSONDecoder()
    async for chunk in model.astream(messages, output_config={"format": _format(schema)}):
        reason = chunk.response_metadata.get("stop_reason") or reason
        # No concatenar bloques de razonamiento ni firmas.
        if fragment := chunk.text:
            raw += fragment
            if first_step_ms is None and "}" in fragment and (match := _FIRST.match(raw)):
                try:
                    decoder.raw_decode(raw, match.end())
                except json.JSONDecodeError:
                    continue  # Un valor de texto también puede contener una llave.
                first_step_ms = round((perf_counter() - start) * 1000)
    if reason == "max_tokens":
        raise ValueError("truncated_plan")
    if reason != "end_turn":
        raise ValueError("incomplete_plan")
    try:
        plan = schema.model_validate_json(raw)
    except ValidationError:
        raise ValueError("invalid_plan") from None
    logger.info(
        "vita_plan first_step_ms=%s complete_ms=%d",
        first_step_ms,
        (perf_counter() - start) * 1000,
    )
    return plan
