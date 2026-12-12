"""Referencias efímeras para dos herramientas que necesitan seleccionar un registro."""

import json
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.safety.provider_privacy import tool_references

# Solo se crean referencias a partir del resultado de la lectura autorizada.
_READS = {
    "list_my_documents": ("items", "read_my_document", "id"),
    "get_my_medications": ("treatments", "record_medication_dose", "dose_id"),
}
_ARGUMENTS = {tool: field for _, tool, field in _READS.values()}


_ARGUMENTS["snooze_dose"] = "dose_id"


async def invoke_with_tool_references(model, prompt: list[BaseMessage]) -> AIMessage:
    references: dict[str, str] = {}
    owners: dict[str, str] = {}
    prepared = []
    for message in prompt:
        if isinstance(message, ToolMessage) and message.name in _READS:
            collection, tool, _ = _READS[message.name]
            try:
                result = json.loads(message.content) if isinstance(message.content, str) else None
                rows = result["data"][collection] if result and result["status"] == "ok" else []
                for row in rows:
                    original = str(UUID(row["id"]))
                    alias = str(uuid4())
                    references[alias], owners[alias] = original, tool
                    row["id"] = alias
            except (TypeError, ValueError, KeyError):
                pass
            else:
                if rows:
                    message = message.model_copy(update={"content": json.dumps(result)})
        prepared.append(message)

    token = tool_references.set(references)
    try:
        answer = await model.ainvoke(prepared)
    finally:
        tool_references.reset(token)

    # Las respuestas con UUID ajenos a este prompt no autorizan acciones.
    calls = []
    for call in answer.tool_calls:
        field = _ARGUMENTS.get(call["name"])
        if field:
            args = dict(call["args"])
            alias = args.pop(field, None)
            if isinstance(alias, str) and owners.get(alias) == (
                "record_medication_dose" if call["name"] == "snooze_dose" else call["name"]
            ):
                args[field] = references[alias]
            call = {**call, "args": args}
        calls.append(call)
    return answer.model_copy(update={"tool_calls": calls}) if calls else answer
