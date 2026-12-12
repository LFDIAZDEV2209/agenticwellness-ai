"""Optional in-app invitation, never a chat turn or a clinical notification."""

import asyncio
import json
import re
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from app.api.deps import get_graph
from app.api.routes.chat import _storage_thread_id
from app.api.security import require_internal_key
from app.core.config import get_settings
from app.llm.factory import get_chat_model
from app.safety.vita_delivery import classify_output, protected_input_reason
from app.vita.routing import capability_scope

router = APIRouter(prefix="/internal/agents", dependencies=[Depends(require_internal_key)])


class Signals(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: UUID
    screen: Literal[
        "home",
        "profile",
        "protocol",
        "wellness-plan",
        "wellness-diet",
        "wellness-exercise",
        "wellness-vitals",
        "wellness-checkin",
        "program",
        "nutrition",
        "exercise",
        "progress",
        "medications",
    ]
    language: Literal["es", "en"]
    hour: int = Field(ge=0, le=23)
    day: int
    streak: int
    closed: bool
    steps: list[Literal["exercise", "diet", "vitals", "emotional", "chest"]]
    meals: list[str] = Field(max_length=10)
    water_ml: int
    water_target_ml: int | None = None
    has_menu: bool
    has_exercise: bool
    doses: int
    symptoms: bool


class Invitation(BaseModel):
    topic: Literal["silent", "menu", "water", "exercise", "checkin", "voice", "celebrate"]
    message: str = Field(max_length=120)


_ACTIONS = {
    "menu": {"type": "navigate", "destination": "wellness-diet"},
    "water": {"type": "register", "destination": "wellness-diet"},
    "exercise": {"type": "navigate", "destination": "wellness-exercise"},
    "checkin": {"type": "register", "destination": "wellness-checkin"},
    "voice": {"type": "open_voice"},
    "celebrate": None,
}


def deliver(data: Signals, draft: Invitation) -> dict:
    text = draft.message.strip()
    if draft.topic == "silent" or not text or data.symptoms:
        return {}
    if data.closed and draft.topic not in {"voice", "celebrate"}:
        return {}
    if draft.topic == "celebrate" and not (data.steps or data.closed):
        return {}
    if draft.topic == "exercise" and (not data.has_exercise or "exercise" in data.steps):
        return {}
    if draft.topic == "menu" and not data.has_menu:
        return {}
    if draft.topic == "water" and data.water_ml >= (data.water_target_ml or 0):
        return {}
    if (
        classify_output(text)
        or protected_input_reason(text)
        or re.search(
            r"[^\w ¿?¡!.,'-]|[\d_]|\b(?:dosis|medicamentos?|medication|dose|síntomas?|symptoms?|"
            r"debes|toma|bebe|haz|must|take|drink|kcal|calorías|calories)\b",
            text,
            re.I,
        )
    ):
        return {}
    return {"message": text, "action": _ACTIONS[draft.topic]}


_PROMPT = """Choose silence unless one short invitation is especially timely for the current
screen and local hour. Write an easy, warm question or congratulations in language. No numbers,
advice, symptoms, medication, health claims, guilt, diagnoses, or instructions. Never say a
step was missed. Use only supplied facts. Do not mention the history or repeat its topic.
Use silent with empty message if unsure. No actions other than selecting one topic."""


@router.post("/nudges")
async def nudge(data: Signals, graph=Depends(get_graph)) -> dict:
    if data.symptoms or data.screen == "medications":
        return {}
    try:
        async with asyncio.timeout(3):
            key = _storage_thread_id(str(data.user_id), f"proactive-{data.user_id}")
            state = await graph.aget_state({"configurable": {"thread_id": key}})
            messages = (state.values or {}).get("messages", []) if state else []
            last = next((m.content for m in reversed(messages) if isinstance(m, HumanMessage)), "")
            if not isinstance(last, str) or protected_input_reason(last):
                return {}
            facts = data.model_dump(exclude={"user_id", "meals", "symptoms"})
            facts["meals"] = sorted(set(data.meals).intersection({"des", "alm", "mer", "cen"}))
            facts["last_topic"] = capability_scope(last) if last else None
            model = get_chat_model(model=get_settings().vita_voice_model, temperature=None)
            draft = await model.with_structured_output(Invitation).ainvoke(
                [SystemMessage(content=_PROMPT), HumanMessage(content=json.dumps(facts))]
            )
            # The latest turn may already have answered this invitation.
            # A model suggestion cannot override that suppression.
            if draft.topic in {
                "nutrition": {"menu", "water"},
                "exercise": {"exercise"},
                "next_step": {"checkin"},
                "progress": {"celebrate"},
            }.get(facts["last_topic"], ()):
                return {}
            return deliver(data, draft)
    except Exception:
        return {}
