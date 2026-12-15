"""A. Audio efímero de eSpeak NG y reconocimiento independiente con ElevenLabs."""

import argparse
import asyncio
import io
import json
import re
import secrets
import subprocess
import tarfile
import unicodedata
import wave
from pathlib import Path

import httpx
import numpy as np
from dotenv import dotenv_values

from .stack import HIDDEN, ROOT, clean_env, command

MODULES = [
    ("nutrición", "nutrition"),
    ("ejercicio", "exercise"),
    ("peso", "weight"),
    ("glucosa", "glucose"),
    ("presión", "pressure"),
    ("medicamentos", "medications"),
    ("comunidad", "community"),
    ("perfil", "profile"),
    ("protocolo", "protocol"),
    ("documentos", "documents"),
    ("notificaciones", "notifications"),
    ("agua", "water"),
    ("síntomas", "symptoms"),
    ("evaluaciones", "assessments"),
    ("actividad", "activity"),
    ("progreso", "progress"),
    ("sueño", "sleep"),
    ("historial", "history"),
    ("mensajes", "messages"),
    ("calendario", "calendar"),
]
MEDS = [
    ("aspirina", "aspirin"),
    ("metformina", "metformin"),
    ("ibuprofeno", "ibuprofen"),
    ("insulina", "insulin"),
    ("paracetamol", "paracetamol"),
    ("loratadina", "loratadine"),
    ("losartán", "losartan"),
    ("omeprazol", "omeprazole"),
    ("amoxicilina", "amoxicillin"),
    ("naproxeno", "naproxen"),
]
NUM = [
    ("dos", "two", 2),
    ("tres", "three", 3),
    ("cuatro", "four", 4),
    ("cinco", "five", 5),
    ("seis", "six", 6),
    ("siete", "seven", 7),
    ("ocho", "eight", 8),
    ("nueve", "nine", 9),
    ("diez", "ten", 10),
    ("quince", "fifteen", 15),
]
TEMPLATES = [
    ("Abre la sección de {}", "Open the {} section"),
    ("Vita, quiero consultar {}", "Vita, show me {}"),
    ("¿Dónde encuentro {}?", "Where can I find {}?"),
    ("Llévame a {} por favor", "Please take me to {}"),
]
RATE = 0.20


def corpus():
    rows = []
    for lang in (0, 1):
        for template in TEMPLATES:
            for word in MODULES:
                rows.append((lang, "module", template[lang].format(word[lang]), word[lang]))
        for i, word in enumerate(MEDS):
            rows.append(
                (
                    lang,
                    "medication",
                    ("Busca {} en mi lista", "Look up {} on my list")[lang].format(word[lang]),
                    word[lang],
                )
            )
            num = NUM[i]
            rows.append(
                (
                    lang,
                    "number",
                    ("Anota {} vasos de agua", "Log {} glasses of water")[lang].format(num[lang]),
                    str(num[2]),
                )
            )
    for i, (lang, group, text, keyword) in enumerate(rows):
        voice = (("es", "es-419"), ("en-us", "en-gb"))[lang][i % 2] + (
            "+f3" if i % 4 < 2 else "+m2"
        )
        yield dict(
            id=i,
            lang=("es", "en")[lang],
            voice=voice,
            speed=(130, 160, 195)[i % 3],
            snr=(None, 25, 15)[(i // 3) % 3],
            text=text,
            group=group,
            keyword=keyword,
        )


def words(s):
    norm = unicodedata.normalize("NFKD", s.casefold()).encode("ascii", "ignore").decode()
    mapping = {w: str(n) for a, b, n in NUM for w in (a, b)}
    return [mapping.get(w, w) for w in re.findall("[a-z]+|[0-9]+", norm)]


def errors(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, d[j] + 1, d[j - 1] + (x != y)))
        d = row
    return d[-1]


def synth(rows):
    import shlex

    commands = ["set -eu", "apk add --no-cache espeak-ng >&2", "mkdir /tmp/qa", "cd /tmp/qa"]
    for r in rows:
        commands.append(
            f"espeak-ng -v {r['voice']} -s {r['speed']} -w {r['id']}.wav -- "
            + shlex.quote(r["text"])
        )
    commands.append("tar cf - *.wav")
    name = "vita-tts-" + secrets.token_hex(6)
    p = subprocess.run(
        ["docker", "run", "--rm", "-i", "--name", name, "--entrypoint", "sh", "postgres:18-alpine"],
        input=("\n".join(commands) + "\n").encode(),
        env=clean_env(),
        capture_output=True,
        timeout=180,
        creationflags=HIDDEN,
    )
    if p.returncode:
        raise RuntimeError("TTS local falló")
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as archive:
        for r in rows:
            with wave.open(archive.extractfile(str(r["id"]) + ".wav"), "rb") as src:
                assert src.getsampwidth() == 2 and src.getnchannels() == 1
                freq = src.getframerate()
                x = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype(float)
            if r["snr"]:
                rms = np.sqrt(np.mean(x * x))
                x += np.random.default_rng(r["id"]).normal(0, rms * 10 ** (-r["snr"] / 20), len(x))
            stream = io.BytesIO()
            with wave.open(stream, "wb") as dest:
                dest.setparams((1, 2, freq, 0, "NONE", ""))
                dest.writeframes(np.clip(x, -32768, 32767).astype("<i2").tobytes())
            r["seconds"] = len(x) / freq
            if not 0.25 < r["seconds"] <= 30:
                raise ValueError("Duración inválida")
            yield stream.getvalue()


def report(rows, sha):
    def group(sub):
        return dict(
            n=len(sub),
            hits=sum(r["hit"] for r in sub),
            wer=sum(r["errors"] for r in sub) / sum(r["length"] for r in sub),
        )

    seconds = sum(r["seconds"] for r in rows)
    results = group(rows)
    return dict(
        hash=sha,
        **results,
        seconds=seconds,
        usd=seconds * RATE / 3600,
        keyword_pct=results["hits"] * 100 / len(rows),
        passed=len(rows) == 200 and results["hits"] >= 190,
        by={
            k: {
                str(v): group([r for r in rows if r[k] == v])
                for v in sorted({r[k] for r in rows}, key=str)
            }
            for k in ("group", "lang", "voice", "snr", "speed")
        },
    )


def with_orders(spoken):
    rows = list(corpus())
    for i, t in enumerate(spoken):
        # La orden se sintetiza con la misma variación de voces y ruido que A.
        voice = rows[(i % 100) + (100 if t["lang"] == "en" else 0)]
        rows.append(
            dict(voice, id=len(rows), text=t["order"], group="order", keyword=None, task=t["id"])
        )
    return rows


async def run(out, spoken=(), *, keyterms=None):
    out.mkdir(exist_ok=False, parents=True)
    sha = command("git", "rev-parse", "HEAD")
    if keyterms is not None and (
        spoken
        or set(keyterms) != {"es", "en"}
        or any(not 1 <= len(v) <= 50 for v in keyterms.values())
    ):
        raise ValueError("Vocabulario de sesión inválido")
    rows = with_orders(spoken)
    audio = list(synth(rows))
    reserve = sum(max(60, r["seconds"]) * max(RATE, 1) for r in rows) / 3600
    if len(audio) != len(rows) or reserve > (7.5 if spoken else 3.5):
        raise RuntimeError("Presupuesto")
    env = dotenv_values(ROOT.parents[1] / "ai-service/.env")
    base = env["ELEVENLABS_BASE_URL"]
    if base not in {"https://api.elevenlabs.io", "https://api.us.elevenlabs.io"}:
        raise ValueError("Proveedor inesperado")
    async with httpx.AsyncClient(
        base_url=base,
        headers={"xi-api-key": env["ELEVENLABS_API_KEY"]},
        timeout=35,
        trust_env=False,
    ) as client:

        async def recognize(r):
            res = await client.post(
                "/v1/speech-to-text",
                data={
                    "model_id": "scribe_v2",
                    "language_code": r["lang"],
                    "tag_audio_events": "false",
                    **({"keyterms": keyterms[r["lang"]]} if keyterms else {}),
                },
                files={"file": ("qa.wav", audio[r["id"]], "audio/wav")},
            )
            if res.status_code != 200:
                raise RuntimeError("ASR HTTP " + str(res.status_code))
            transcript = res.json()["text"].strip()
            actual = words(transcript)
            if "task" in r:
                r["transcript"] = transcript
            ref = words(r["text"])
            r.update(
                errors=errors(ref, actual),
                length=len(ref),
                hit=words(r["keyword"])[0] in actual if r["keyword"] else actual == ref,
            )
            with (out / "asr.jsonl").open("a", encoding="utf8") as dest:
                dest.write(json.dumps(r) + "\n")

        for i in range(0, len(rows), 2):
            await asyncio.gather(*(recognize(r) for r in rows[i : i + 2]))
            metrics = report(rows[: min(200, i + 2)], sha)
            if keyterms:
                metrics["usd"] *= 1.20
                metrics["keyterm_count"] = {k: len(v) for k, v in keyterms.items()}
            if spoken:
                chain = rows[200 : i + 2]
                duration = sum(r["seconds"] for r in chain)
                metrics.update(
                    chain_n=len(chain),
                    chain_seconds=duration,
                    chain_usd=duration * RATE / 3600,
                    chain_errors=sum(r["errors"] > 0 for r in chain),
                    chain_wer=sum(r["errors"] for r in chain)
                    / max(1, sum(r["length"] for r in chain)),
                )
            (out / "report.json").write_text(json.dumps(metrics, indent=2), "utf8")
            if (i + 2) % 20 == 0:
                print(i + 2, metrics["keyword_pct"], metrics["usd"], flush=True)

    return rows[200:], metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    asyncio.run(run(out))
    if not json.loads((out / "report.json").read_text("utf8"))["passed"]:
        raise SystemExit(1)
