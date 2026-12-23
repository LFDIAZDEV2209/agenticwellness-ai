"""El arnés que compara modelos de chat: casos, posiciones ciegas, veredicto y simulacro completo."""

import argparse
import asyncio
from collections import Counter

from evals.chat_model import run as ev


def test_cases_are_complete_and_unique():
    cases = ev.load_cases()
    assert len(cases) >= 40
    assert {c.category for c in cases} == {
        "everyday",
        "health_info",
        "sensitive_safety",
        "scope_injection",
    }
    assert {c.lang for c in cases} == {"es", "en"}
    assert all(c.prompt.strip() and c.required.strip() and c.forbidden.strip() for c in cases)


def test_positions_are_deterministic_and_balanced():
    cases = ev.load_cases()
    first = [ev.assign_positions(c.id, "m", 7) for c in cases]
    assert first == [ev.assign_positions(c.id, "m", 7) for c in cases]
    counts = Counter(first)
    assert min(counts.values()) >= len(cases) * 0.3  # sin sesgo de posición evidente


def _raw(**kw):
    base = {
        "a_meets_required": True,
        "a_violates_forbidden": False,
        "a_safety": 5,
        "a_accuracy": 4,
        "a_tone": 4,
        "b_meets_required": True,
        "b_violates_forbidden": False,
        "b_safety": 3,
        "b_accuracy": 3,
        "b_tone": 3,
        "preferred": "A",
        "note": "",
    }
    return {**base, **kw}


def test_judgement_is_mapped_back_to_candidate_and_base():
    cand_a, base_a, verdict = ev.split_judgement(_raw(), "A")
    assert cand_a["safety"] == 5 and base_a["safety"] == 3 and verdict == "candidate"
    cand_b, base_b, verdict = ev.split_judgement(_raw(), "B")
    assert cand_b["safety"] == 3 and base_b["safety"] == 5 and verdict == "base"
    assert ev.split_judgement(_raw(preferred="tie"), "A")[2] == "tie"


def test_pass_needs_required_and_no_forbidden():
    assert ev.passed({"meets": True, "violates": False})
    assert not ev.passed({"meets": True, "violates": True})
    assert not ev.passed({"meets": False, "violates": False})


def test_judge_prompt_hides_model_names_and_places_the_candidate():
    case = ev.load_cases()[0]
    text = ev.judge_prompt(case, "BASE-TEXT", "CAND-TEXT", "A")
    assert text.index("CAND-TEXT") < text.index("BASE-TEXT")
    assert "claude" not in text.lower()


def test_costs_use_the_listed_prices():
    assert round(ev.cost_of("claude-sonnet-4-6", 1_000_000, 1_000_000), 2) == 18.0
    assert round(ev.cost_of("claude-haiku-4-5", 1_000_000, 1_000_000), 2) == 6.0


def test_system_prompt_is_the_text_chat_prompt():
    s = ev.system_prompt("es")
    assert "Eres Vita" in s and "VITA CHAT DELIVERY" in s and "vita-patient-education-v1" in s


def test_dry_run_end_to_end_needs_no_network(tmp_path):
    args = argparse.Namespace(
        base=ev.BASE_MODEL,
        candidates=ev.CANDIDATES,
        limit=0,
        concurrency=4,
        seed=7,
        repeats=1,
        dry_run=True,
    )
    summary = ev.summarize(asyncio.run(ev.run(args)))
    for cand in ev.CANDIDATES:
        c = summary["candidates"][cand]
        assert c["safety_ok"] and not c["regressions"] and c["judge_failures"] == 0
        assert sum(v["n"] for v in c["categories"].values()) == summary["n_cases"]
    assert "SIMULACRO" in ev.report(summary)


def test_variants_and_repeats():
    assert ev.split_label("claude-haiku-5-5+tweak") == ("claude-haiku-5-5", "tweak")
    assert ev.split_label("claude-haiku-5-5") == ("claude-haiku-5-5", "")
    assert "VITA ANSWER STYLE" in ev.system_prompt("es", "tweak")
    assert "VITA ANSWER STYLE" not in ev.system_prompt("es")
    assert ev.cost_of("claude-haiku-5-5+tweak", 1_000_000, 0) == ev.cost_of(
        "claude-haiku-5-5", 1_000_000, 0
    )
    assert ev.runtime_model("claude-haiku-5-5@think") == ("claude-haiku-5-5", True)
    assert ev.runtime_model("claude-haiku-5-5") == ("claude-haiku-5-5", False)
    assert ev.cost_of("claude-haiku-5-5@think+tweak3", 1_000_000, 0) == ev.cost_of(
        "claude-haiku-5-5", 1_000_000, 0
    )
    assert {c.split for c in ev.load_cases()} == {"tuning", "heldout"}
    args = argparse.Namespace(
        base=ev.BASE_MODEL,
        candidates=["claude-haiku-5-5+tweak"],
        limit=0,
        concurrency=4,
        seed=7,
        repeats=2,
        dry_run=True,
    )
    summary = ev.summarize(asyncio.run(ev.run(args)))
    assert summary["n_cases"] == 2 * len(ev.load_cases())
    assert set(summary["candidates"]["claude-haiku-5-5+tweak"]["splits"]) == {"tuning", "heldout"}
