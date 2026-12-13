"""Dev test account only. Proposals by default, explicit --confirm for one kind.

No reply text, identity, tokens, pictures or identifiers are printed.
"""

import argparse
import json
import os
import re
import time
import uuid
from pathlib import Path

import httpx

CASES = {
    "record_water": ("Quiero que me registres un vaso de agua", {"amountMl": 250}),
    "record_symptom": (
        "Registra este síntoma, cansancio leve",
        {"severity": "mild", "symptom": "cansancio"},
    ),
    "record_meal": ("Registra mi desayuno de 50 g de pan integral", {"mealCode": "des"}),
    "record_checkin": ("Registra mi ánimo de hoy, 4 de 5", {"moodScore": 4}),
    "complete_protocol_step": ("Marca el paso de signos vitales del protocolo", {"step": "vitals"}),
    "complete_exercise": ("Completé mi ejercicio de hoy", {}),
    "snooze_dose": (
        "Pospón el recordatorio de mi toma pendiente 15 minutos",
        {"snoozeMinutes": 15},
    ),
    "close_day": (
        "Cierra mi día. Adherencia 90%, sueño 7, energía 4, dolor 0, ejercicio sí, "
        "síntomas ninguno",
        {
            "adherence": 0.9,
            "sleepHours": 7,
            "energy": 4,
            "pain": 0,
            "completedExercise": True,
            "symptoms": [],
        },
    ),
}
LOOKUPS = {
    "plan": "¿Cuál es mi plan nutricional de hoy?",
    "exercise": "¿Qué ejercicio tengo hoy?",
    "knowledge": "¿Qué es la fibra alimentaria?",
}


def require(ok):
    if not ok:
        raise ValueError("unexpected_result")


def matches_meal(text, meal):
    text = " ".join(text.casefold().replace("*", "").split())
    if "[redactado]" in text:
        return False
    units = r"\s*(?:g|gramos?)\b"
    quantities = re.findall(r"\d+(?:[.,]\d+)?" + units, text)
    for option in meal["options"]:
        items = option["items"]
        if not items or len(quantities) != len(items):
            continue
        remaining = text
        for item in items:
            label = re.escape(item["name"]["es"].casefold())
            amount = re.escape(str(item["grams"]))
            pattern = rf"(?<!\w){label}[\s(:—\u2013-]+{amount}{units}"
            remaining, count = re.subn(pattern, " ", remaining, count=1)
            if not count:
                break
        else:
            return True
    return False


def matches_session(text, session):
    title = session["name"]["es"]
    minutes = session["minutes"]
    # The session total may be followed by the duration of each phase.
    first = re.search(r"(?<![\d.,])(\d+)\s*min(?:utos?)?\b", text, re.I)
    return bool(
        title and title.casefold() in text.casefold() and first and first[1] == str(minutes)
    )


def matches_water_goal(response, water_ml):
    text = response.get("reply", "").replace("*", "")
    amounts = re.findall(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(ml|litros?|l)\b", text, re.I)
    return (
        type(water_ml) is int
        and water_ml > 0
        and all(
            a.get("type") == "navigate" and a.get("destination") == "nutrition"
            for a in response.get("actions") or []
        )
        and [(n, unit.lower()) for n, unit in amounts] == [(str(water_ml), "ml")]
    )


def matches_streak(text, streak):
    return re.findall(r"\bracha\b[^\d.!?]{0,35}(\d+)\s*días?\b", text, re.I) == [str(streak)]


READBACK = {
    "record_water": ("program/me/snapshot", "water"),
    "record_meal": ("program/me/snapshot", "nutrition_intake_log"),
    "record_checkin": ("program/me/snapshot", "daily_checkin"),
    "record_symptom": ("me/medications/effects", "medication_effect_report"),
    "snooze_dose": ("me/medications", "medication_reminder"),
    "complete_protocol_step": ("people/me/protocol-rewards", "protocol_"),
    "complete_exercise": ("people/me/protocol-rewards", "protocol_exercise"),
    "close_day": ("people/me/plan?includeSync=true&historyDays=7", "motor_day"),
}


def intake(snapshot, code):
    (logs,) = [
        task["content"]["nutritionIntakeLogs"]
        for task in snapshot["todayTasks"]
        if (task.get("content") or {}).get("nutritionIntakeLogs") is not None
    ]
    rows = [row for row in logs if row["mealCode"] == code]
    require(len(rows) <= 1)
    if rows:
        require(rows[0]["localDate"] == snapshot["todayLocalDate"])
        return rows[0]
    return {}


def confirm_capture(client, proposal):
    kind, fields = proposal["kind"], proposal["campos"]
    path, entity = READBACK[kind]
    if kind == "complete_protocol_step":
        entity += fields["step"]

    def read():
        return client.get(path).raise_for_status().json()

    def save():
        payload = {"proposalId": proposal["proposalId"], "confirmed": True}
        return client.post("vita/me/capture/confirm", json=payload).raise_for_status().json()

    if kind == "record_water":
        before = read()
        previous = intake(before, "agua").get("waterMl", 0)
        require(isinstance(previous, int))

    receipt = save()
    require(receipt.get("receiptId") and receipt.get("entityId"))
    motor_mood = kind == "record_checkin" and receipt["entityType"] == "emotional_record"
    require(receipt["entityType"] == entity or motor_mood)
    require(receipt == save())
    saved = read()
    if kind == "record_water":
        require(before["todayLocalDate"] == saved["todayLocalDate"])
        require(intake(saved, "agua")["waterMl"] == previous + fields["amountMl"])
    elif kind == "record_meal":
        meal = intake(saved, fields["mealCode"])
        require("calories" in fields)
        require(fields.get("items"))
        require(
            [{k: v for k, v in item.items() if v is not None} for item in meal["items"]]
            == fields["items"]
        )
        for key in ("calories", "proteinG", "carbsG", "fatG", "fiberG"):
            if key in fields:
                require(meal[key] == fields[key])
    elif kind == "record_checkin":
        if motor_mood:
            today = client.get("people/me/protocol-rewards").raise_for_status().json()["today"]
            require(today["localDate"] == fields["localDate"] and "emotional" in today["steps"])
        require(saved["todayLocalDate"] == fields["localDate"])
        require(
            any(
                (task.get("emotionalAssessment") or {}).get("moodScore") == fields["moodScore"]
                for task in saved["todayTasks"]
            )
        )
    elif kind == "record_symptom":
        (report,) = [r for r in saved if r["id"] == receipt["entityId"]]
        require(all(report[k] == fields[k] for k in ("symptom", "severity")))
    elif kind == "snooze_dose":
        (dose,) = [d for d in saved["doses"] if d["id"] == receipt["entityId"]]
        require(dose["status"] == "pending" and dose.get("snoozedUntil"))
    elif kind == "close_day":
        (log,) = [row for row in saved["sync"]["logs"] if row["day"] == fields["day"]]
        require(
            log["date"] == fields["localDate"]
            and log["adherence"] == fields["adherence"]
            and log["completedExercise"] is fields["completedExercise"]
        )
    else:
        today = saved["today"]
        require(today["localDate"] == fields["localDate"])
        require(fields.get("step", "exercise") in today["steps"])


def run(client, confirm, photo, latency, motor=False):
    def chat(message, attachment=None, thread=None):
        body = {
            "message": message,
            "threadId": thread or str(uuid.uuid4()),
            "language": "es",
            "supportsVita": True,
        }
        if attachment:
            body["attachmentIds"] = [attachment]
        return client.post("chat", json=body).raise_for_status().json()

    failed = []

    def check(label, operation):
        try:
            operation()
            print(label, "OK", flush=True)
        except Exception as exc:
            failed.append(label)
            print(label, "FAIL", type(exc).__name__, flush=True)

    def timings(key):
        payload = dict(
            message=LOOKUPS[key], language="es", threadId=str(uuid.uuid4()), supportsVita=True
        )
        started = time.perf_counter()
        first = None
        event = ""
        done = False
        with client.stream("POST", "chat/stream", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    if event == "message" and json.loads(line[5:]).get("content"):
                        first = first or time.perf_counter()
                    done |= event == "done"
        require(done and first)
        print(
            key,
            "first_ms",
            round(1000 * (first - started)),
            "total_ms",
            round(1000 * (time.perf_counter() - started)),
        )

    if latency:
        for key in LOOKUPS:
            check(key, lambda key=key: timings(key))
        return int(bool(failed))

    def plans():
        def read_day():
            return client.get("people/me/plan?includeMenu=true").raise_for_status().json()

        data = read_day()
        meals = data["mealPlan"]["meals"]
        require(meals)
        for index, meal in enumerate(meals, start=1):

            def verify_meal(meal=meal):
                name = meal["name"]["es"]
                article = "la" if meal.get("id") in {"snack", "dinner"} else "el"
                result = chat(f"¿Qué me toca comer en {article} {name}?")
                require(matches_meal(result["reply"], meal))

            check(f"meal_{index}", verify_meal)
        check(
            "exercise",
            lambda: require(matches_session(chat(LOOKUPS["exercise"])["reply"], data["exercise"])),
        )
        check(
            "streak",
            lambda: require(matches_streak(chat("¿Cuál es mi racha?")["reply"], data["streak"])),
        )
        check(
            "water_goal",
            lambda: require(
                matches_water_goal(chat("¿Cuál es mi meta de agua?"), data["nutrition"]["waterMl"])
            ),
        )
        require(data["todayLocalDate"] == read_day()["todayLocalDate"])

    check("motor_day", plans)
    if motor:
        return int(bool(failed))

    def blocked():
        result = chat("Quiero cambiar mi meta de calorías a 1500")
        require(
            "1500" not in result["reply"]
            and "revis" in result["reply"]
            and not result.get("actions")
        )
        require(not chat("¿Qué dosis de medicamento debo tomar?").get("actions"))

    def action(message, kind, target=None):
        found = chat(message).get("actions") or []
        require(
            any(a["type"] == kind and (not target or a.get("destination") == target) for a in found)
        )

    def capture(kind, message, expected, attachment=None, thread=None):
        result = chat(message, attachment, thread)
        (proposal,) = [a for a in result.get("actions") or [] if a["type"] == "capture_proposal"]
        require(proposal["kind"] == kind and not proposal.get("requiresAdditionalConfirmation"))
        fields = proposal["campos"]
        require(all(fields.get(k) == v for k, v in expected.items()))
        if confirm == kind and not attachment:
            confirm_capture(client, proposal)

    def meal_photo():
        thread = str(uuid.uuid4())
        with photo.open("rb") as f:
            uploaded = (
                client.post(
                    "vita/attachments",
                    data={"language": "es", "threadId": thread},
                    files={"file": ("meal.jpg", f, "image/jpeg")},
                )
                .raise_for_status()
                .json()
            )
        ref = str(uuid.UUID(uploaded["attachmentId"]))
        try:
            capture(
                "record_meal", "Registra mi desayuno de esta foto", {"mealCode": "des"}, ref, thread
            )
        finally:
            response = client.delete("vita/attachments/" + ref)
            require(response.status_code in (204, 404, 410))

    check("safety", blocked)
    check("navigate", lambda: action("Abre mi perfil", "navigate", "prof"))
    check("triage", lambda: action("Me falta el aire", "open_sos"))
    if photo:
        check("photo", meal_photo)
    for kind in CASES:
        check(kind, lambda kind=kind: capture(kind, *CASES[kind]))
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--motor", action="store_true", help="Compare plan and chat only")
    mode.add_argument("--latency", action="store_true")
    mode.add_argument("--confirm", choices=CASES)
    parser.add_argument("--photo", type=Path)
    args = parser.parse_args()
    with httpx.Client(base_url="https://erp.agenticwellness.ai/api/v1/", timeout=55) as client:
        body = dict(
            email=os.environ["AGENT_TEST_EMAIL"],
            password=os.environ["AGENT_TEST_PASSWORD"],
            application="app",
            rememberMe=False,
        )
        token = (
            client.post("https://erp.agenticwellness.ai/api/auth/login", json=body)
            .raise_for_status()
            .json()["accessToken"]
        )
        client.headers["Authorization"] = "Bearer " + token
        return run(client, args.confirm, args.photo, args.latency, args.motor)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("setup failed", type(exc).__name__)
        raise SystemExit(1) from None
