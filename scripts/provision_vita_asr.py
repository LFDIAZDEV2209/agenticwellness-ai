"""Prepara una rama de voz de prueba. Por defecto solo verifica, sin activar tráfico."""

import argparse
import os
import re
import sys

import httpx

from scripts.provision_vita_ui import AGENT, BRANCH, PATH, find_tool, pages

TRIAL = "vita-ui-asr-es-v1"
# Vocabulario público de la app. Nunca incluir nombres de personas ni tratamientos.
TERMS = (
    "Vita",
    "Agentic Wellness",
    "nutrición",
    "historial",
    "hidratación",
    "signos vitales",
    "glucosa",
    "suplementos",
    "medicación",
    "cierre del día",
    "estado de ánimo",
    "protocolo",
    "ejercicio",
    "kilocalorías",
    "mililitros",
)


def _read(client: httpx.Client, branch: str, tool: str) -> dict:
    data = client.get(PATH, params={"branch_id": branch}).raise_for_status().json()
    if (
        data["agent_id"] != AGENT
        or data["branch_id"] != branch
        or branch == data["main_branch_id"]
        or tool not in data["conversation_config"]["agent"]["prompt"]["tool_ids"]
    ):
        raise ValueError("branch_mismatch")
    return data


def provision(client: httpx.Client, pin: str, *, apply: bool = False) -> str:
    """Solo deriva de la versión fijada. Nunca modifica una rama existente."""
    if not re.fullmatch(r"agtvrsn_[a-zA-Z0-9]+", pin):
        raise ValueError("pin")
    branches = list(pages(client, PATH + "/branches"))
    source = [b for b in branches if b["name"] == BRANCH and not b["is_archived"]]
    trials = [b for b in branches if b["name"] == TRIAL]
    if len(source) != 1 or len(trials) > 1 or (trials and trials[0]["is_archived"]):
        raise ValueError("branches")
    tool = find_tool(client)
    if not tool:
        raise ValueError("missing_tool")
    parent = _read(client, source[0]["id"], tool)
    if parent["version_id"] != pin:
        raise ValueError("pin_mismatch")
    config = {
        "agent": {"language": "es", "disable_first_message_interruptions": False},
        "turn": {"turn_eagerness": "patient"},
        "asr": {"keywords": list(TERMS)},
    }
    if trials:
        branch = trials[0]["id"]
    elif not apply:
        return "pending"
    else:
        response = client.post(
            PATH + "/branches",
            json={
                "name": TRIAL,
                "parent_version_id": pin,
                "conversation_config": config,
            },
        ).raise_for_status()
        branch = response.json()["created_branch_id"]
    candidate = _read(client, branch, tool)
    if not re.fullmatch(r"agtvrsn_[a-zA-Z0-9]+", candidate["version_id"]):
        raise ValueError("version")
    if candidate["version_id"] == pin or any(
        candidate["conversation_config"][section].get(key) != value
        for section, fields in config.items()
        for key, value in fields.items()
    ):
        raise ValueError("configuration_mismatch")
    return candidate["version_id"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        with httpx.Client(
            base_url="https://api.elevenlabs.io/v1/convai",
            headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
            timeout=25,
            trust_env=False,
        ) as client:
            print(provision(client, os.environ["VITA_ELEVENLABS_VERSION_ID"], apply=args.apply))
    except (KeyError, ValueError, httpx.HTTPError) as exc:
        print("Verificación fallida", type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
