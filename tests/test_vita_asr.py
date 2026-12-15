"""La preparación de ASR no activa el piloto ni modifica la versión fijada."""

import json

import httpx
import pytest

from scripts.provision_vita_asr import AGENT, BRANCH, PATH, TRIAL, provision
from scripts.provision_vita_ui import TOOL


def test_asr_preview_and_repeat():
    created = []

    def handle(request: httpx.Request):
        path = request.url.path
        if path == "/tools":
            return httpx.Response(200, json={"tools": [{"id": "ui", "tool_config": TOOL}]})
        if path == PATH + "/branches":
            if request.method == "POST":
                body = json.loads(request.content)
                assert body["parent_version_id"] == "agtvrsn_pin"
                assert body["name"] == TRIAL
                created.append(body["conversation_config"])
                return httpx.Response(200, json={"created_branch_id": "trial"})
            rows = [{"id": "parent", "name": BRANCH, "is_archived": False}]
            if created:
                rows.append({"id": "trial", "name": TRIAL, "is_archived": False})
            return httpx.Response(
                200, json={"results": rows, "meta": {"page_size": 10, "total": len(rows)}}
            )
        assert request.method == "GET" and path == PATH
        branch = request.url.params["branch_id"]
        config = json.loads(json.dumps(created[0])) if branch == "trial" else {}
        config.setdefault("agent", {})["prompt"] = {"tool_ids": ["ui"]}
        return httpx.Response(
            200,
            json={
                "branch_id": branch,
                "main_branch_id": "main",
                "agent_id": AGENT,
                "version_id": "agtvrsn_new" if branch == "trial" else "agtvrsn_pin",
                "conversation_config": config,
            },
        )

    with httpx.Client(
        transport=httpx.MockTransport(handle), base_url="https://example.invalid"
    ) as client:
        with pytest.raises(ValueError, match="pin_mismatch"):
            provision(client, "agtvrsn_old", apply=True)
        assert provision(client, "agtvrsn_pin") == "pending"
        assert not created
        for _ in range(2):
            assert provision(client, "agtvrsn_pin", apply=True) == "agtvrsn_new"
        assert len(created) == 1
        assert set(created[0]) == {"agent", "turn", "asr"}
        assert created[0]["turn"]["turn_eagerness"] == "patient"
        assert "nutrición" in created[0]["asr"]["keywords"]
        assert created[0]["agent"] == {
            "language": "es",
            "disable_first_message_interruptions": False,
        }
        created[0]["agent"]["language"] = "en"
        with pytest.raises(ValueError, match="configuration_mismatch"):
            provision(client, "agtvrsn_pin", apply=True)
        assert len(created) == 1
