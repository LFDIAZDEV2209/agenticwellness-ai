"""Perfil usa un interruptor. Solo se ofrece si cambia al destino explícito."""

import pytest

from app.voice.client_ui import choose


def page(i, lang=None, risk="confirm"):
    nodes = [dict(role="scroll", ref=f"s{i}", risk="free", position=i * 460)]
    if lang:
        nodes.append(dict(name="Guardar idioma", role="button", ref="row", risk=risk, value=lang))
    return {
        "status": "changed" if i else "observed",
        "remaining": 14 - i,
        "view": {"screen": "prof", "nodes": nodes},
    }


START = {"action": "observe", "value": "prof|language_change"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("order", "current", "target"),
    [
        ("Pon el idioma en inglés", "es", "en"),
        ("Switch the language to English", "es", "en"),
        ("Cambia a español", "en", "es"),
        ("Set the language to Spanish", "en", "es"),
    ],
)
async def test_language_after_scroll(order, current, target):
    history = [(START, page(0))]
    for i in range(3):
        cmd = await choose(order, "prof", history)
        assert cmd == {"action": "scroll", "value": "down", "ref": f"s{i}"}
        history.append((cmd, page(i + 1, current if i == 2 else None)))
    assert await choose(order, "prof", history) == {"action": "tap", "value": target, "ref": "row"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("order", "lang", "risk"),
    [
        ("Switch to English", "en", "confirm"),
        ("No cambies a inglés", "es", "confirm"),
        ("English or Spanish", "es", "confirm"),
        ("Cambiar idioma", "es", "confirm"),
        ("Switch to English", "es", "free"),
        ("Switch to English", "unknown", "confirm"),
    ],
)
async def test_no_implicit_toggle(order, lang, risk):
    assert await choose(order, "prof", [(START, page(0, lang, risk))]) is None
