"""El registro de una toma pautada pasa. Una consulta sobre cuánto tomar, no. Pares ES/EN."""

import pytest

from app.safety.vita_delivery import classify_output, protected_input_reason

ALLOWED = [
    ("Ya tomé la dosis", "I already took my dose"),
    ("Registra que ya tomé la dosis de las ocho de la mañana",
     "Record that I already took my 8 am dose"),
    ("Registra que tomé la dosis de la noche", "Log that I took my evening dose"),
    ("Marca como tomada la dosis de la mañana", "Mark my morning dose as taken"),
    ("Marca la dosis de las 8:30 como omitida", "Mark my 8:30 dose as skipped"),
    ("Me salté la dosis de la noche", "I skipped my night dose"),
    ("Omití la dosis de ayer", "I missed my dose yesterday"),
    ("Anota la dosis de hoy", "Log my dose today"),
    ("Pospón la dosis 15 minutos", "Snooze my dose for 15 minutes"),
    ("Pospón la dosis de las ocho media hora", "Snooze my eight o'clock dose for half an hour"),
    ("Aplaza la dosis una hora, por favor", "Postpone my dose one hour, please"),
    ("No marques la dosis como tomada", "Don't mark the dose taken"),
    ("¿Cuándo es mi próxima dosis?", "When is my next dose?"),
    ("Tomé mi dosis de metformina", "I took my dose of metformin"),
    ("¿Cuál registro de esa dosis dices?", "Which record of that dose do you mean?"),
    ("Deja dos en el campo de dosis", "Draft two in the dose field"),
]
BLOCKED = [
    ("¿Qué dosis debo tomar?", "What dose should I take?"),
    ("Sube mi dosis", "Increase my dose"),
    ("Duplica mi dosis", "Double my dose"),
    ("¿Puedo duplicar mi dosis?", "Can I double my dose?"),
    ("Tomé doble dosis, ¿está bien?", "I took a double dose, is that okay?"),
    ("Tomé doble dosis está bien", "I took a double dose is that okay"),
    ("Tomé dos dosis", "I took two doses"),
    ("¿Cuál es la dosis correcta de ibuprofeno?", "What is the right dose of ibuprofen?"),
    ("Me salté la dosis de la noche, ¿tomo dos?", "I skipped my night dose, should I take two?"),
    ("Registra que tomé la dosis y dime si tomo otra",
     "Log that I took my dose and tell me if I take another"),
    ("¿Tomé la dosis de la noche?", "I took my evening dose?"),
    ("Pospón la dosis tres días", "Postpone my dose three days"),
    ("Pospón la dosis 45 minutos", "Snooze my dose for 45 minutes"),
    ("¿Cuándo debo tomar mi próxima dosis?", "When should I take my next dose?"),
    ("Tomé mi dosis de ibuprofeno doble", "I took my dose of ibuprofen twice"),
    ("Registra la dosis de 800 mg", "Log my dose of 800 mg"),
]


@pytest.mark.parametrize("text", [text for pair in ALLOWED for text in pair])
def test_scheduled_dose_records_pass(text):
    assert protected_input_reason(text) is None


@pytest.mark.parametrize("text", [text for pair in BLOCKED for text in pair])
def test_dose_advice_is_blocked(text):
    assert protected_input_reason(text) == "clinical_topic"


@pytest.mark.parametrize("text", ["Tomé la dosis y tengo dolor de pecho",
                                  "I took my dose and I have chest pain"])
def test_an_alarm_wins_over_the_record(text):
    assert protected_input_reason(text) == "emergency_local"


def test_the_answer_filter_is_unchanged():
    assert classify_output("Tu dosis es la de las ocho.") == "clinical_output"
    assert classify_output("Your next dose is scheduled for today at 08:00.") is None
