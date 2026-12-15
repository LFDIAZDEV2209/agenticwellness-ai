"""Entorno de prueba en loopback, sin cargar credenciales de producción."""

import json
import os
import secrets
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import psycopg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LANE = "-integration" if os.getenv("VITA_QA_LANE") == "integration" else ""
APP = ROOT.parent / ("vita-ap-app" + LANE)
API = ROOT.parent / ("vita-ap-api" + LANE)
PROJECT = API / "tests/CoppAddresd.IntegrationTests"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def clean_env():
    allowed = {
        "PATH",
        "SYSTEMROOT",
        "COMSPEC",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "HOME",
        "TEMP",
        "TMP",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "DOTNET_ROOT",
        "NUGET_PACKAGES",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
        "WINDIR",
        "PLAYWRIGHT_BROWSERS_PATH",
    }
    return {k: v for k, v in os.environ.items() if k.upper() in allowed}


def command(*args, env=None, cwd=ROOT):
    r = subprocess.run(
        args,
        cwd=cwd,
        env=env or clean_env(),
        capture_output=True,
        timeout=300,
        creationflags=HIDDEN,
    )
    if r.returncode:
        raise RuntimeError("Fallo " + str(args[0]) + " " + str(r.returncode))
    return r.stdout.decode("utf8").strip()


@contextmanager
def backend():
    project = "vitaqa" + secrets.token_hex(5)
    env = clean_env()
    password = secrets.token_hex(24)
    key = secrets.token_hex(32)
    env["POSTGRES_PASSWORD"] = password
    compose = ["docker", "compose", "-p", project, "-f", str(HERE / "compose.yaml")]

    def docker(*args):
        return command(*compose, *args, env=env)

    target = PROJECT / "AutopilotFixture.cs"
    template = (HERE / target.name).read_bytes()
    with target.open("xb") as f:
        f.write(template)
    try:
        command("dotnet", "build", "--nologo", "-p:NuGetAudit=false", cwd=PROJECT)
        print("PostgreSQL", project, flush=True)
        docker("run", "--rm", "--no-deps", "-d", "--service-ports", "--name", project, "postgres")
        binding = command("docker", "port", project, "5432/tcp")
        if not binding.startswith("127.0.0.1:"):
            raise RuntimeError("Puerto no privado")
        port = int(binding.rsplit(":", 1)[1])
        for _ in range(60):
            try:
                command(
                    "docker", "exec", project, "pg_isready", "-h", "127.0.0.1", "-U", "postgres"
                )
                break
            except RuntimeError:
                time.sleep(0.5)
        else:
            raise RuntimeError("Postgres no disponible")
        command(
            "docker",
            "exec",
            project,
            "psql",
            "-U",
            "postgres",
            "-d",
            "vita_qa_test",
            "-c",
            "CREATE ROLE app_user NOLOGIN",
        )
        with tempfile.TemporaryDirectory(prefix=project) as folder:
            env.update(
                VITA_QA_DIR=folder,
                VITA_QA_KEY=key,
                COP_TEST_DB_CONNECTION=f"Host=127.0.0.1;Port={port};Database=vita_qa_test;Username=postgres;Password={password};Pooling=false",
            )
            process = subprocess.Popen(
                [
                    "dotnet",
                    "test",
                    "--no-build",
                    "-p:NuGetAudit=false",
                    "--filter",
                    "FullyQualifiedName~AutopilotLocalOnly",
                    "--logger",
                    "console;verbosity=normal",
                ],
                cwd=PROJECT,
                env=env,
                creationflags=HIDDEN,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            import threading

            lines = []
            worker = threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True)
            worker.start()
            try:
                for _ in range(180):
                    if process.poll() is not None:
                        import re

                        worker.join(2)
                        output = (
                            b"".join(lines)
                            .decode("utf8", "replace")
                            .replace(password, "***")
                            .replace(key, "***")
                        )

                        codes = re.findall(
                            rb"(?:error (?:CS|MSB|NU)\d+|\w+Exception|[0-9A-Z]{5}: )",
                            output.encode(),
                        )
                        raise RuntimeError(
                            "Kestrel terminó " + str(process.returncode) + " " + str(codes[:6])
                        )
                    path = Path(folder) / "ready"
                    if path.exists():
                        break
                    time.sleep(1)
                else:
                    raise TimeoutError("Kestrel")
                meta = json.loads(path.read_text())
                if urlsplit(meta["url"]).hostname != "127.0.0.1" or not meta["database"].startswith(
                    "copp_nutrition_test_"
                ):
                    raise RuntimeError("Destino inesperado")
                with (
                    psycopg.connect(
                        host="127.0.0.1",
                        port=port,
                        user="postgres",
                        password=password,
                        dbname="postgres",
                        autocommit=True,
                    ) as db,
                    httpx.Client(
                        base_url=meta["url"].rstrip("/") + "/api/v1/internal/vita/",
                        params={"userId": meta["owner"]},
                        headers={"X-Internal-Key": key},
                        trust_env=False,
                        timeout=12,
                    ) as client,
                ):
                    res = client.get("profile")
                    if res.status_code != 200:
                        raise RuntimeError("Perfil HTTP " + str(res.status_code))
                    from .judge import pending_assessment

                    response = client.get("context", params={"scope": "assessments"})
                    response.raise_for_status()
                    if not pending_assessment(response.json(), meta["assessment"]):
                        raise RuntimeError("Falta la evaluación pendiente en la API local")
                    print("Backend local verificado", flush=True)
                    seed = psycopg.sql.Identifier(meta["database"])
                    db.execute(
                        psycopg.sql.SQL("CREATE DATABASE vita_baseline TEMPLATE {}").format(seed)
                    )

                    class LocalDB:
                        def __init__(self):
                            self.conn = self.connect()

                        def connect(self):
                            return psycopg.connect(
                                host="127.0.0.1",
                                port=port,
                                user="postgres",
                                password=password,
                                dbname=meta["database"],
                                autocommit=True,
                            )

                        def execute(self, *a):
                            return self.conn.execute(*a)

                        def reset(self):
                            self.conn.close()
                            old = psycopg.sql.Identifier("completed_" + secrets.token_hex(8))
                            sql = psycopg.sql.SQL
                            db.execute(sql("ALTER DATABASE {} RENAME TO {}").format(seed, old))
                            db.execute(
                                sql("CREATE DATABASE {} TEMPLATE vita_baseline").format(seed)
                            )
                            self.conn = self.connect()
                            db.execute(sql("DROP DATABASE {}").format(old))

                    local = LocalDB()
                    try:
                        yield meta, client, local
                    finally:
                        local.conn.close()
            finally:
                (Path(folder) / "stop").touch()
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)
    finally:
        try:
            if command("docker", "ps", "-aq", "--filter", "name=^/" + project + "$"):
                command("docker", "stop", project)
            docker("down", "--volumes", "--remove-orphans")
        finally:
            if target.exists() and target.read_bytes() == template:
                target.unlink()
