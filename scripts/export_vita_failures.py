"""Exporta fallos aún vigentes a un fichero privado cifrado. No imprime texto del usuario."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from sqlalchemy import text

from app.core.config import get_settings
from app.db.engine import async_session
from app.voice.evidence import decrypt, encrypt


async def export(path: Path):
    secret = get_settings().vita_voice_context_secret
    export_key = os.environ["VITA_EXPORT_KEY"]
    if len(export_key) < 32:
        raise ValueError("VITA_EXPORT_KEY requiere al menos 32 caracteres")
    async with async_session() as db:
        rows = (
            await db.execute(
                text("""
            SELECT id,ciphertext,recorded_at FROM ai.vita_evidence
            WHERE category='turn' AND failed AND expires_at>now()
            ORDER BY recorded_at DESC LIMIT 1000
        """)
            )
        ).all()
    result = [
        dict(
            at=row.recorded_at.isoformat(),
            **json.loads(decrypt(secret, "turn", row.id, row.ciphertext)),
        )
        for row in rows
    ]
    blob = encrypt(
        export_key, "export", "failures", json.dumps(result, ensure_ascii=False).encode()
    )
    with path.open("xb") as output:
        output.write(blob)
    print("Fallos exportados", len(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    asyncio.run(export(parser.parse_args().output))
