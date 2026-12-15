"""Dos migraciones con el mismo padre impiden `upgrade head` y la app no arranca."""

from pathlib import Path

from alembic.script import ScriptDirectory

ROOT = Path(__file__).parents[1]


def test_una_sola_cabeza_de_alembic():
    heads = ScriptDirectory(str(ROOT / "alembic")).get_heads()
    assert len(heads) == 1, f"Encadena las migraciones: hay varias cabezas {sorted(heads)}"
