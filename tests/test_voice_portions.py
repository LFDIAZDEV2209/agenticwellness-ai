"""Porciones por la ruta vita_voice completa: lo dicho literal, lo demás estimado por código."""

import json

import pytest

from app.safety.vita_delivery import classify_output
from app.vita.portions import read_foods, revise
from tests.test_vita_capture import backend, bodies  # noqa: F401
from tests.test_vita_voice import rig  # noqa: F401
from tests.test_voice_direct_plan import calls, published, say, voice  # noqa: F401


def foods(voice, index=-1):  # noqa: F811
    sent = bodies(voice.requests, "propose")[index]["estimate"]["foods"]
    return [(f["name"], f["grams"], f["estimated"]) for f in sent]


@pytest.mark.parametrize(
    "text,language,code,expected,marks",
    [
        ("Registra mi desayuno: dos huevos con arepa y un café.", "es", "des",
         [("huevos", 100, True), ("arepa", 80, True), ("café", 200, True)],
         "huevos, arepa y café, con porciones estimadas. En total, 195 kcal."),
        ("Log my breakfast: two eggs with toast and a coffee", "en", "des",
         [("eggs", 100, True), ("toast", 24, True), ("coffee", 200, True)],
         "eggs, toast and coffee. I estimated the portions. In total, 195 kcal."),
        ("Almorcé pollo con arroz y ensalada", "es", "alm",
         [("pollo", 120, True), ("arroz", 150, True), ("ensalada", 85, True)],
         "con porciones estimadas. En total"),
        ("I had chicken with rice and salad for lunch", "en", "alm",
         [("chicken", 120, True), ("rice", 150, True), ("salad", 85, True)],
         "I estimated the portions"),
        ("Registra mi cena: sopa de verduras y pan", "es", "cen",
         [("sopa de verduras", 245, True), ("pan", 27, True)],
         "con porciones estimadas. En total"),
        ("Log my snack: an apple and some nuts", "en", "mer",
         [("apple", 150, True), ("nuts", 28, True)], "I estimated the portions"),
        ("Registra mi almuerzo: 120 gramos de manzana y un banano", "es", "alm",
         [("manzana", 120, False), ("banano", 120, True)],
         "120 gramos de manzana y banano. La porción de banano es estimada."),
        ("Log my lunch: 120 grams of apple and a banana", "en", "alm",
         [("apple", 120, False), ("banana", 120, True)],
         "120 grams of apple and banana. I estimated the banana."),
    ],
)
async def test_meal_is_proposed_with_marked_estimates(
    voice, text, language, code, expected, marks  # noqa: F811
):
    voice.store.record.language = language
    spoken = await say(voice, text)
    assert foods(voice) == expected
    assert bodies(voice.requests, "propose")[0]["meal"]["mealCode"] == code
    assert marks in spoken and "195 kcal" in spoken
    assert not bodies(voice.requests, "confirm")
    [[action]] = published(voice)
    assert action["kind"] == "record_meal"
    assert calls(voice) == 0


@pytest.mark.parametrize(
    "text,language,expected",
    [
        ("Registra mi almuerzo: 120 gramos de manzana y 90 gramos de banano", "es",
         [("manzana", 120, False), ("banano", 90, False)]),
        ("Log my lunch: 120 grams of apple and 90 grams of banana", "en",
         [("apple", 120, False), ("banana", 90, False)]),
    ],
)
async def test_spoken_grams_are_literal(voice, text, language, expected):  # noqa: F811
    voice.store.record.language = language
    spoken = await say(voice, text)
    assert foods(voice) == expected
    assert "estimad" not in spoken and "estimated" not in spoken


@pytest.mark.parametrize(
    "text,language,question",
    [
        ("Registra mi desayuno", "es", "¿Qué comiste?"),
        ("Registra mi cena, por favor", "es", "¿Qué comiste?"),
        ("Ya almorcé", "es", "¿Qué comiste?"),
        ("Log my breakfast", "en", "What did you eat?"),
        ("Log my snack", "en", "What did you eat?"),
        ("Registra que comí dos huevos con arepa", "es",
         "¿Fue desayuno, almuerzo, merienda o cena?"),
        ("Log that I ate two eggs with toast", "en",
         "Was it breakfast, lunch, a snack or dinner?"),
        ("Registra mi almuerzo: un plato de zorblaxina", "es",
         "No tengo zorblaxina en mi lista de alimentos. ¿Qué llevaba?"),
        ("Log my lunch: a plate of zorblaxine", "en",
         "I don't have zorblaxine in my food list. What was in it?"),
    ],
)
async def test_asks_only_for_what_is_missing(voice, text, language, question):  # noqa: F811
    voice.store.record.language = language
    spoken = await say(voice, text)
    assert question in spoken and "gram" not in spoken
    assert not voice.requests and not published(voice)
    assert calls(voice) == 0


@pytest.mark.parametrize(
    "first,answer,language,expected",
    [
        ("Registra mi almuerzo", "pollo con arroz", "es",
         [("pollo", 120, True), ("arroz", 150, True)]),
        ("Log my lunch", "chicken and rice", "en", [("chicken", 120, True), ("rice", 150, True)]),
        ("Registra mi almuerzo: un plato de zorblaxina", "Arroz con pollo", "es",
         [("arroz", 150, True), ("pollo", 120, True)]),
        ("Registra que comí dos huevos", "El almuerzo", "es", [("huevos", 100, True)]),
    ],
)
async def test_answer_completes_the_meal(voice, first, answer, language, expected):  # noqa: F811
    voice.store.record.language = language
    asked = await say(voice, first)
    await say(voice, first, reply_of(asked), answer, ordinal=2)
    assert foods(voice) == expected
    assert bodies(voice.requests, "propose")[-1]["meal"]["mealCode"] == "alm"
    assert calls(voice) == 0


def reply_of(stream):
    chunks = [json.loads(x[6:]) for x in stream.splitlines() if x.startswith("data: {")]
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if "choices" in c)


@pytest.mark.parametrize(
    "first,correction,language,code,expected",
    [
        ("Registra mi desayuno: dos huevos y un banano", "No, eran tres huevos", "es", "des",
         [("huevos", 150, True), ("banano", 120, True)]),
        ("Log my breakfast: two eggs and a banana", "No, it was three eggs", "en", "des",
         [("eggs", 150, True), ("banana", 120, True)]),
        ("Registra mi desayuno: dos huevos y un banano", "No comí banano", "es", "des",
         [("huevos", 100, True)]),
        ("Registra mi desayuno: dos huevos y un banano", "No, fue la cena", "es", "cen",
         [("huevos", 100, True), ("banano", 120, True)]),
        ("Log my breakfast: two eggs and a banana", "No, 90 grams of banana", "en", "des",
         [("eggs", 100, True), ("banana", 90, False)]),
    ],
)
async def test_correction_proposes_again(
    voice, first, correction, language, code, expected  # noqa: F811
):
    voice.store.record.language = language
    proposed = await say(voice, first)
    spoken = await say(voice, first, reply_of(proposed), correction, ordinal=2)
    assert len(bodies(voice.requests, "propose")) == 2
    assert foods(voice) == expected
    assert bodies(voice.requests, "propose")[-1]["meal"]["mealCode"] == code
    assert not bodies(voice.requests, "confirm")
    assert "195 kcal" in spoken and len(published(voice)) == 2
    assert calls(voice) == 0


@pytest.mark.parametrize("text", ["No", "No, cancela", "Sí", "No, abre ejercicio", "No sé"])
def test_other_replies_are_not_corrections(text):
    before = [{"name": "huevos", "key": "eggs", "grams": 100, "estimated": True}]
    assert revise(before, text) is None


def test_unknown_names_are_never_matched_to_another_food():
    [unknown] = read_foods("zorblaxina")
    assert unknown.key is None and unknown.grams is None


def test_grams_without_evidence_stay_blocked():
    assert classify_output("Para tu almuerzo: unos 300 gramos de arroz.", turn=[])
