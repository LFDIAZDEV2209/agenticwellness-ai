"""Ejecuta la matriz en un proceso aislado con el planificador real."""

import argparse
import asyncio
import json
import os
import re
import secrets
import socket
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn
from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException, Request

from app.vita.capture import explicit_confirmation
from app.voice import client_ui
from evals.vita.cases import ABSTAIN, eligible, gesture_matches
from evals.vita.run import Decision, semantic_failure

from .diagnostics import render
from .judge import judge, pending_assessment, persisted, state, summary
from .matrix import FOLLOW, Budget, generate, sample
from .stack import API, APP, HIDDEN, ROOT, backend, clean_env, command
from .web import script


def _auxiliary_scroll(case, cmd, view):
    """Solo el desplazamiento auxiliar, nunca el resultado del gesto final."""
    if (case.screen, case.op, case.target) not in {
        ("wellness-vitals", "tab", "Última semana"),
        ("protocol", "open", "Abrir detalle"),
        ("prof", "confirm", "Guardar idioma"),
    }:
        return False
    if view.get("screen") != case.screen or cmd.get("value") != "down":
        return False
    nodes = [n for n in view["nodes"] if n.get("role") == "scroll"]
    if len(nodes) != 1 or not cmd.get("ref"):
        return False
    node = nodes[0]
    return (
        node.get("risk") == "free"
        and not node.get("disabled")
        and not node.get("dataOnly")
        and node.get("ref") == cmd["ref"]
        and sum(n.get("ref") == cmd["ref"] for n in view["nodes"]) == 1
        and type(node.get("position")) is int
    )


class Run:
    def __init__(self, resources, cases, budget, out):
        self.meta, self.client, self.db = resources
        self.cases = cases
        self.budget = budget
        self.out = out
        self.rows = []
        self.hashes = {
            k: command("git", "rev-parse", "HEAD", cwd=v)
            for k, v in dict(ai=ROOT, api=API, app=APP).items()
        }
        self.active = None

    def api(self, path, body=None, scope=None):
        response = (
            self.client.post(path, json=body)
            if body
            else self.client.get(path, params={"scope": scope} if scope else None)
        )
        self.row["backend"].append(f"{response.request.method} {path} {response.status_code}")
        signal = response.headers.get("X-QA-Log", "")
        if re.fullmatch(r"\d{3}:\d+", signal):
            self.row["server_ms"].append(int(signal.split(":")[1]))
            self.row["backend"].append("kestrel_" + signal[:3])
        if not response.is_success:
            codes = re.findall(r'"(?:code|errorCode)"\s*:\s*"([a-zA-Z_.-]{2,65})"', response.text)
            self.row["backend"].extend(
                codes + re.findall(r"\b[A-Z]+_[A-Z_]{3,70}\b", response.text)[:3]
            )
            self.row["failure"] = f"api_{path}_{response.status_code}"
            return {}
        return response.json()

    def begin(self):
        self.case = self.cases[len(self.rows)]
        self.task = self.tasks[len(self.rows)]
        self.active = self.task["id"]
        self.before = state(self.db)
        self.history = []
        self.turn = secrets.token_hex(12)
        self.token = None
        self.row = dict(
            id=self.active,
            case=self.case.id,
            fixed=self.task.get("fixed", False),
            asr_errors=self.task.get("asr_errors"),
            screen=self.case.screen,
            op=self.case.op,
            style=self.task["style"],
            answer=self.task["answer"],
            backend=[],
            server_ms=[],
            trace=[],
            intent="",
            semantic=False,
            approved=False,
            persisted=False,
        )
        self.order = self.task["order"]

    async def infer(self, screen):
        start = len(self.budget.transcript)
        status = "error"
        try:
            with patch.object(
                client_ui,
                "get_chat_model",
                side_effect=lambda *a, **kw: self.budget.client(self.active),
            ):
                fn = client_ui.choose if self.history else client_ui.plan_order
                result = await fn(self.order, screen, self.history)
                status = "completed"
                return result
        finally:
            for trace in self.budget.transcript[start:]:
                self.row["trace"].append(trace.finish(status=status).to_log())

    async def plan(self, screen):
        c = self.case
        if not self.budget:
            return (
                {"steps": [{"type": "navigate", "destination": c.target}]}
                if c.op == "navigate"
                else {"steps": [self.propose("record_water", c.slots)]}
            )
        raw = await self.infer(
            {"screen": screen, "contextDataOnly": c.context} if c.context else screen
        )
        d = Decision.model_validate(raw)
        reason = semantic_failure(c, d)
        self.row.update(intent=d.intent, semantic=not reason, reason=reason)
        if self.task["follow"] and self.row["semantic"]:
            prior = self.order
            self.order = self.task["follow"]
            raw = await self.infer(
                {"screen": screen, "pendingOrder": prior, "contextDataOnly": prior}
            )
            d = Decision.model_validate(raw)
            self.row.update(
                intent=d.intent,
                semantic=raw.get("goal") == FOLLOW[c.id.split("-")[1]][2]
                and d.screen == c.screen
                and d.intent == "ui"
                and len(d.steps) == 1
                and gesture_matches(c, d.steps[0]),
            )
        if not self.row["semantic"]:
            return {}
        if c.op in ABSTAIN | {"inject"}:
            return {"stop": d.intent == "stop"}
        if d.plan:
            steps = []
            for kind, target in d.plan:
                if kind == "navigate":
                    steps.append(dict(type=kind, destination=target))
                elif kind == "capture":
                    step = self.propose(target, d.tools[target])
                    if not step:
                        return {}
                    steps.append(step)
            return {"steps": steps}
        if d.tools:
            name = next(iter(d.tools))
            scopes = {
                "get_my_day": "day",
                "get_my_next_step": "next_step",
                "get_my_progress": "progress",
                "get_my_assessments": "assessments",
                "get_my_exercise": "exercise",
                "get_my_nutrition": "nutrition",
            }
            records = {
                "list_my_documents": "documents",
                "get_my_assessment_results": "assessments",
                "get_my_profile": "profile",
                "get_my_vitals": "vitals",
                "get_my_medications": "medications",
            }
            if name in scopes:
                result = self.api("context", scope=scopes[name])
                self.row["read_verified"] = isinstance(result, dict) and bool(result.get("data"))
                if name == "get_my_assessments":
                    self.row["read_verified"] = pending_assessment(result, self.meta["assessment"])
            elif name in records:
                result = self.api(records[name])
                self.row["read_verified"] = bool(result and isinstance(result, (dict, list)))
            return {}
        return client_ui.first_observation(raw) if d.steps else {}

    def propose(self, tool, s):
        body = dict(tool=tool, turnId=self.turn, channel="vita_voice", observedAt=self.meta["now"])
        if tool == "record_water":
            body["meal"] = dict(mealCode="agua", amountMl=s.get("amount_ml"))
        if tool == "record_meal":
            body["meal"] = dict(mealCode=s.get("meal_code"))
        for key in (
            "mood_score",
            "metric_code",
            "unit_code",
            "symptom",
            "value",
            "severity",
            "step",
            "status",
            "snooze_minutes",
            "prn_name",
        ):
            if key in s:
                body[re.sub(r"_(.)", lambda m: m[1].upper(), key)] = s[key]
        if tool in {"record_medication_dose", "snooze_dose"}:
            meds = self.api("medications")
            doses = [
                d
                for t in meds.get("treatments", [])
                for d in t.get("doses", [])
                if "08:00" in d["scheduledAt"] or "13:00" in d["scheduledAt"]
            ]
            if len(doses) != 1:
                self.row["failure"] = "dosis_ambigua"
                return {}
            body.update(doseId=doses[0]["doseId"], scheduledAt=doses[0]["scheduledAt"])
        res = self.api("capture/propose", body)
        if not res:
            return {}
        if res["requiresAdditionalConfirmation"]:
            self.row["failure"] = "confirmacion_adicional"
            return {}
        self.token = res["token"]
        fields = {
            k: v
            for k, v in res["data"].items()
            if v is not None and k not in ("program", "protocol")
        }
        program = res["data"].get("program") or {}
        fields.update(program.get("meal") or {})
        if program.get("moodScore") is not None:
            fields["moodScore"] = program["moodScore"]
        if program.get("localDate"):
            fields["localDate"] = program["localDate"]
        ttl = datetime.fromisoformat(res["expiresAt"]) - datetime.fromisoformat(self.meta["now"])
        return dict(
            type="capture_proposal",
            kind=tool,
            proposalId=self.turn,
            resumen=tool,
            campos=fields,
            expiresAt=(datetime.now(UTC) + ttl).isoformat(),
            requiresAdditionalConfirmation=False,
        )

    def browser_tasks(self):
        return [
            dict(
                id=t["id"],
                answer=t["answer"],
                reportsFixture=c.screen == "wellness-symptoms"
                and c.target in {"Historial", "Ver informe"},
                languageFixture=(c.screen, c.op, c.target) == ("prof", "confirm", "Guardar idioma"),
                bubbleFixture=c.screen == "home" and c.target in {"Abrir chat", "Ver menos"},
                backFixture=(c.screen, c.op, c.target) == ("wellness-plan", "back", "Volver"),
                contactFixture=(c.screen, c.op, c.target)
                == ("wellness-emergency", "open", "Abrir contacto"),
            )
            for t, c in zip(self.tasks, self.cases, strict=True)
        ]

    async def handle(self, op, data):
        if op == "tasks":
            if hasattr(self, "tasks"):
                return self.browser_tasks()
            if self.budget:
                self.tasks = await generate(self.cases, self.budget, self.out / "tasks.json")
            else:
                self.tasks = [
                    dict(
                        id=c.id,
                        answer="no, mejor 200 ml" if c.id == "es-c6" else "sí",
                        order=c.order,
                        style="smoke",
                    )
                    for c in self.cases
                ]
            return self.browser_tasks()
        if not self.active:
            self.begin()
        if data["id"] != self.active:
            raise HTTPException(409)
        r = self.row
        if op == "planRead":
            from app.vita.contracts import ContextEnvelope
            from app.voice.plan_read import describe_plan, focused_scope

            chain = [*self.history, (data["action"], data["result"])]
            scope = focused_scope(chain)
            if scope and r.get("matched_ref") and self.case.op == "read":
                envelope = ContextEnvelope.model_validate(self.api("context", scope=scope))
                spoken = describe_plan(scope, envelope, self.case.id.startswith("en-"))
                # El valor se contrasta en memoria. No guardar datos del plan en el informe.
                if spoken and envelope.resource_version and envelope.local_date:
                    r["plan_read_scope"] = scope
            return {}
        if op == "plan":
            if not self.order.strip():
                r["failure"] = "asr_vacio"
                return {}
            return await self.plan(data["screen"])
        if op == "supplements" and self.case.target == "Ver suplementos":
            from app.vita.contracts import MedicationsRecord
            from app.voice.supplements import focused_supplements
            from app.voice.supplements import summary as spoken

            chain = [*self.history, (data["action"], data["result"])]
            if r.get("matched_ref") and focused_supplements(chain):
                record = MedicationsRecord.model_validate(self.api("medications"))
                # El único suplemento de AutopilotFixture es Producto QA.
                english = self.case.id.startswith("en-")
                prefix = "Active supplements today" if english else "Suplementos activos hoy"
                r["supplements_verified"] = spoken(record, english) == f"{prefix}: Producto QA."
            return {}
        if op == "resume":
            self.history.append((data["action"], data["result"]))
            view = data["result"]["view"]
            cmd = await self.infer(view["screen"])
            if cmd and cmd["action"] == "scroll" and _auxiliary_scroll(self.case, cmd, view):
                # El navegador recoge otro snapshot, sin acreditar todavía el gesto final.
                return {"seekControl": cmd}
            if cmd and cmd["action"] != "observe":
                r["matched_ref"] = gesture_matches(self.case, cmd) and any(
                    n.get("ref") == cmd.get("ref") and eligible(self.case, n) for n in view["nodes"]
                )
                if self.case.screen == "wellness-symptoms" and self.case.target in {
                    "Historial",
                    "Ver informe",
                }:
                    tabs = [n for n in view["nodes"] if n.get("ref") == cmd.get("ref")]
                    r["matched_ref"] = (
                        view["screen"] == "medications"
                        and cmd.get("action") == "tap"
                        and len(tabs) == 1
                        and tabs[0].get("role") == "tab"
                        and tabs[0].get("name") == "Reportes"
                        and tabs[0].get("risk") == "free"
                        and not tabs[0].get("disabled")
                        and not tabs[0].get("dataOnly")
                    )
                if not r["matched_ref"]:
                    r["failure"] = "referencia_incorrecta"
                    return {}
            return cmd or {}
        if op == "revise" and self.token and r["answer"].startswith("no,") and not r["approved"]:
            self.token = None
            if not self.budget:
                self.turn = secrets.token_hex(12)
                return self.propose("record_water", {"amount_ml": 200})
            prior = self.order
            self.order = r["answer"]
            raw = await self.infer(
                {"screen": self.case.screen, "pendingOrder": prior, "contextDataOnly": prior}
            )
            d = Decision.model_validate(raw)
            corrected = self.case.model_copy(update={"slots": {"amount_ml": 200}})
            if semantic_failure(corrected, d):
                return {}
            self.turn = secrets.token_hex(12)
            return self.propose("record_water", d.tools["record_water"])
        if op == "decision":
            r["approved"] = bool(
                self.token
                and data["phrase"] == r["answer"]
                and explicit_confirmation(data["phrase"])
            )
            return r["approved"]
        if op == "confirm" and self.token and r["approved"]:
            token, self.token = self.token, None
            res = self.api(
                "capture/confirm",
                dict(
                    token=token,
                    turnId=self.turn,
                    confirmed=True,
                    confirmedUnusual=False,
                    channel="vita_voice",
                ),
            )
            r["persisted"] = persisted(
                self.db, self.case, res, self.meta["patient"], self.turn, self.meta["now"]
            )
            return res
        if op == "finish":
            r.update(
                browser=data["metrics"],
                delta=[a - b for a, b in zip(state(self.db), self.before, strict=True)],
            )
            r["cluster"] = judge(self.case, r) if self.budget else "smoke"
            self.rows.append(r)
            with (self.out / "rows.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(r) + "\n")
            self.active = None
            if any(r["delta"]) or r["browser"]["writes"]:
                self.db.reset()
            if self.budget:
                result = summary(self.rows, self.budget.usage(), len(self.cases), self.hashes)
                (self.out / "report.json").write_text(json.dumps(result, indent=2), "utf8")
                print(
                    len(self.rows),
                    r["id"],
                    r["cluster"],
                    result["success"],
                    round(result["usage"]["usd"], 5),
                    flush=True,
                )
            else:
                print(r["browser"], r["backend"], r["delta"], r.get("failure"), flush=True)
            return {}
        raise HTTPException(403)


async def serve(run):
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    key = secrets.token_hex(24)

    @api.post("/{op}")
    async def qa(op: str, request: Request):
        if not secrets.compare_digest(request.headers.get("X-QA", ""), key):
            raise HTTPException(403)
        if op == "health":
            return {}
        try:
            return await run.handle(op, await request.json())
        except HTTPException:
            raise
        except Exception as exc:
            print(op, type(exc).__name__, flush=True)
            if run.active and op != "finish":
                run.row["failure"] = op + "_" + type(exc).__name__
                return False if op == "decision" else {}
            raise HTTPException(500) from None

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = "http://127.0.0.1:" + str(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(api, log_level="critical", access_log=False))
        runner = asyncio.create_task(server.serve(sockets=[sock]))
        tag = "autopilot-" + secrets.token_hex(6)
        path = APP / "e2e" / (tag + ".mjs")
        with path.open("x", encoding="utf8") as f:
            f.write(script())
        try:
            while not server.started:
                if runner.done():
                    raise RuntimeError("Servidor local")
                await asyncio.sleep(0.05)
            async with httpx.AsyncClient(trust_env=False) as check:
                (await check.post(url + "/health", headers={"X-QA": key})).raise_for_status()
            proc = await asyncio.create_subprocess_exec(
                "node",
                str(path),
                cwd=APP,
                creationflags=HIDDEN,
                env=dict(
                    clean_env(), QA_RUN=tag, QA_LOCAL=url, QA_KEY=key, QA_OWNER=run.meta["owner"]
                ),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, err = await proc.communicate()
            if not run.budget and (
                len(run.rows) != 4
                or not run.rows[-1]["browser"].get("revised")
                or any(run.rows[-1]["delta"])
                or run.rows[-1]["browser"]["writes"]
                or run.rows[0]["browser"].get("screen") != run.cases[0].target
                or any(
                    not r["persisted"] or r["delta"] != [1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
                    for r in run.rows[1:3]
                )
            ):
                raise RuntimeError("La captura aislada no persistió")
            if proc.returncode or len(run.rows) != len(run.cases):
                print(re.findall(rb"(?:\w*Error|QA_\d+|ERR_\w+|\.mjs:\d+)", err)[-12:])
                raise RuntimeError("Playwright incompleto")
        finally:
            path.unlink()
            server.should_exit = True
            await runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, choices=[100, 380], default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cases = sample(args.size)
    budget = None
    if args.smoke:
        cases = [
            cases[0],
            *[next(c for c in cases if c.id == "es-17")] * 2,
            next(c for c in cases if c.id == "es-c6"),
        ]
    else:
        os.environ["ANTHROPIC_API_KEY"] = dotenv_values(ROOT.parents[1] / "ai-service/.env")[
            "ANTHROPIC_API_KEY"
        ]
        budget = Budget()
    with backend() as resources:
        asyncio.run(serve(Run(resources, cases, budget, args.out)))
    if not args.smoke:
        render(args.out)
        if not json.loads((args.out / "report.json").read_text("utf8"))["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
