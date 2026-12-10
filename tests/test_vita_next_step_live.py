"""Probe opcional del runtime Python contra el fixture Kestrel + PostgreSQL de BACK."""

import os

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from app.core.config import get_settings
from app.graph.graph import build_graph
from app.tools.registry import TOOLS_BY_NAME
from app.vita.routing import capability_scope
from tests.fakes import FakeToolAwareModel


async def test_motor_checkin_next_step_from_live_backend(monkeypatch):
    url = os.getenv("COP_VITA_NEXT_STEP_URL")
    if not url:
        pytest.skip("Requiere el fixture HTTP Motor 365 de BACK")
    user_id = os.environ["COP_VITA_NEXT_STEP_USER"]
    settings = get_settings()
    monkeypatch.setattr(settings, "backend_base_url", url.rstrip("/"))
    monkeypatch.setattr(settings, "internal_api_key", os.environ["COP_VITA_NEXT_STEP_KEY"])

    question = "¿Qué me queda hoy?"
    tool = f"get_my_{capability_scope(question, unambiguous=True)}"
    graph = build_graph(
        model=FakeToolAwareModel(
            responses=[AIMessage(content="¿Quieres completar el cierre de hoy?")]
        ),
        tools=[TOOLS_BY_NAME[tool]],
        prepare_tools=[tool],
        checkpointer=MemorySaver(),
    )
    result = await graph.ainvoke(
        {"input": question},
        config={
            "configurable": {"thread_id": "qa::motor", "user_id": user_id, "vita_safety": True}
        },
    )
    evidence = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(evidence) == 1
    assert '"kind":"complete_checkin"' in evidence[0].content
    assert '"basis":"pending_motor_checkin"' in evidence[0].content
    assert result["data_sources"] == [{"capability": "next_step", "caseUse": "Motor365.CurrentDay"}]
    assert not result.get("app_actions")
